"""Board API over an in-process ASGI transport: auth, information hiding, move handling, long-poll, streaming, restart."""

import asyncio

import httpx
import pytest

from agents.runner import run_bot
from bots.heuristic import HeuristicBot
from bots.random_bot import RandomBot
from client.client import AdminClient, ApiError, GameClient, IllegalMove
from engine.core import Action
from engine.games.sergeant_major.audit import cards_mentioned
from server.app import create_app

ADMIN = "test-admin-token"
URL = "http://board"


def board(tmp_path):
    app = create_app(tmp_path, admin_token=ADMIN)
    return app, httpx.ASGITransport(app=app)


async def new_game(transport, seats=("human", "llm", "bot:random"), seed=5, config=None):
    async with AdminClient(URL, ADMIN, transport=transport) as admin:
        return await admin.create_game(config=config or {"hands": 3}, seats=seats, seed=seed)


def seat_client(transport, created, seat):
    return GameClient(URL, created["seats"][seat]["token"], created["game_id"], transport=transport)


def test_tokens_are_checked_and_scoped(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        async with AdminClient(URL, "wrong", transport=transport) as impostor:
            with pytest.raises(ApiError) as denied:
                await impostor.create_game()
            assert denied.value.status == 403
        first, second = await new_game(transport), await new_game(transport)
        stranger = GameClient(URL, first["seats"][0]["token"], second["game_id"], transport=transport)
        with pytest.raises(ApiError) as wrong_game:
            await stranger.view()
        assert wrong_game.value.status == 403
        async with AdminClient(URL, ADMIN, transport=transport) as admin:
            with pytest.raises(IllegalMove, match="which seat"):
                await admin.game(first["game_id"]).view()
            assert (await admin.game(first["game_id"]).view(seat=2))["seat"] == 2

    asyncio.run(go())


def test_each_seat_sees_only_its_own_cards(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        created = await new_game(transport)
        state = app.state.store.games[created["game_id"]].session.state
        for seat in range(3):
            async with seat_client(transport, created, seat) as client:
                hidden = {c for s in range(3) if s != seat for c in state.hands[s]} | set(state.kitty)
                assert not cards_mentioned(await client.view()) & hidden
                assert not cards_mentioned(await client.log()) & hidden

    asyncio.run(go())


def test_bad_moves_are_rejected_with_reasons_and_retries_are_idempotent(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        created = await new_game(transport)
        async with seat_client(transport, created, 0) as dealer, seat_client(transport, created, 1) as other:
            with pytest.raises(IllegalMove, match="not a legal trump"):
                await dealer.act(Action("trump", "NT"))
            with pytest.raises(IllegalMove, match="not your turn"):
                await other.act(Action("trump", "H"))
            first = await dealer.act(Action("trump", "H"), idempotency_key="t1")
            again = await dealer.act(Action("trump", "H"), idempotency_key="t1")
            assert first == again and first["phase"] == "discard"
            assert len(app.state.store.games[created["game_id"]].session.actions) == 1

    asyncio.run(go())


def test_wait_returns_as_soon_as_it_is_your_turn(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        created = await new_game(transport)
        async with seat_client(transport, created, 0) as dealer, seat_client(transport, created, 1) as leader:
            waiting = asyncio.create_task(leader.wait(timeout=10))
            await asyncio.sleep(0.05)
            assert not waiting.done()
            await dealer.act(Action("trump", "S"))
            hand = (await dealer.view())["my_hand"]
            await dealer.act(Action("discard", tuple(hand[:4])))
            result = await asyncio.wait_for(waiting, 5)
            assert result["is_my_turn"] and result["phase"] == "play"

    asyncio.run(go())


def test_bots_finish_a_game_over_http_and_the_stream_replays_it(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        created = await new_game(transport, seats=("bot:random", "bot:heuristic", "bot:random"))
        clients = [seat_client(transport, created, s) for s in range(3)]
        bots = [RandomBot(1), HeuristicBot(), RandomBot(2)]
        await asyncio.gather(*(run_bot(c, b) for c, b in zip(clients, bots)))
        session = app.state.store.games[created["game_id"]].session
        assert session.status.over
        streamed = [item async for item in clients[1].stream()]
        assert [i["seq"] for i in streamed] == [e.seq for e in session.visible_events(1)]
        assert streamed[-1]["status"]["game_over"]
        async with AdminClient(URL, ADMIN, transport=transport) as admin:
            assert len(await admin.game(created["game_id"]).events()) == len(session.events)
        for client in clients:
            await client.close()

    asyncio.run(go())


def test_games_survive_a_server_restart(tmp_path):
    async def play_some():
        app, transport = board(tmp_path)
        created = await new_game(transport)
        async with seat_client(transport, created, 0) as dealer:
            await dealer.act(Action("trump", "D"))
            await dealer.act(Action("discard", tuple((await dealer.view())["my_hand"][:4])))
        return created, [e.to_dict() for e in app.state.store.games[created["game_id"]].session.events]

    created, before = asyncio.run(play_some())
    restarted = create_app(tmp_path, admin_token=ADMIN)
    after = [e.to_dict() for e in restarted.state.store.games[created["game_id"]].session.events]
    assert after == before


def test_play_screen_is_served(tmp_path):
    async def go():
        app, transport = board(tmp_path)
        async with httpx.AsyncClient(transport=transport, base_url=URL) as http:
            home = await http.get("/")
            assert home.status_code == 307 and home.headers["location"] == "/play/"
            page = await http.get("/play/")
            assert page.status_code == 200 and "Sergeant Major" in page.text
            assert (await http.get("/play/app.js")).status_code == 200

    asyncio.run(go())
