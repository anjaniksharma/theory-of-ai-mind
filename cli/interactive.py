"""`cardcli join`: play a whole game from one terminal. Same API and same view as every other seat."""

from __future__ import annotations

import asyncio
from typing import Any

from client.client import GameClient, IllegalMove
from engine.core import Action, action_space_from_dict
from engine.core.cards import pretty
from engine.games import get_game

HELP = """Type your move when asked: a card (QS, 10h, ks), several cards for give/discard (2C 7D), or a suit for
trumps (hearts, H). Other commands: hand, history, rules, help, quit."""


def legal_text(space: dict[str, Any]) -> str:
    if space["type"] == "choose_k":
        what = f"choose {space['k']} card(s)"
    elif space["type"] == "choose_int":
        what = f"choose a number {space['lo']}–{space['hi']}"
    else:
        what = "choose one"
    options = " ".join(pretty(o) if len(o) == 2 else o for o in space.get("options", []))
    note = f" — {space['note']}" if space.get("note") else ""
    return f"Your move ({space['kind']}): {what}{note}\n  options: {options}"


async def join(client: GameClient) -> None:
    view = await client.view()
    game = get_game(view["game"])
    print(f"Joined {client.game_id} as seat {view['seat']}.\n{HELP}\n")
    cursor, waiting_for = -1, None
    while True:
        status = await client.wait(timeout=1.5)
        for item in await client.log(after_seq=cursor):
            cursor = item["seq"]
            print(f"  {item['text']}")
        if status["game_over"]:
            view = await client.view()
            result = view["result"]
            scores = ", ".join(f"{'you' if s == view['seat'] else f'seat {s}'} {v:+d}" for s, v in enumerate(result["scores"]))
            print(f"\nGame over. Final scores: {scores}.")
            print("The agents' reasoning for this game is saved in their traces (data/traces/ on the host).")
            return
        if not status["is_my_turn"]:
            if status["to_act"] != waiting_for:
                waiting_for = status["to_act"]
                who = ", ".join(f"seat {s}" for s in waiting_for)
                print(f"  … waiting for {who} ({status['phase']})" if who else "  …")
            continue
        waiting_for = None
        view = await client.view()
        print("\n" + game.render(view, "recent", pretty=True))
        print(legal_text(view["action_space"]))
        if not await _move(client, game, view):
            print("Left the game; it waits for you. Rejoin with: cardcli join")
            return


async def _move(client: GameClient, game: Any, view: dict[str, Any]) -> bool:
    space = action_space_from_dict(view["action_space"])
    while True:
        try:
            line = (await asyncio.to_thread(input, "your move> ")).strip()
        except EOFError:
            return False
        if not line:
            continue
        word, _, rest = line.partition(" ")
        word = word.lower()
        if word in ("quit", "exit"):
            return False
        if word == "help":
            print(HELP)
            continue
        if word == "hand":
            print(" ".join(pretty(c) for c in view["my_hand"]))
            continue
        if word == "history":
            print(game.render(await client.view(), "full", pretty=True))
            continue
        if word == "rules":
            print(await client.rules())
            continue
        raw = rest if word in (space.kind, "play", "give", "discard", "trump") and rest else line
        action = Action(space.kind, space.coerce(raw))
        error = space.validate(action)
        if error:
            print(f"  {error}")
            continue
        try:
            await client.act(action)
            return True
        except IllegalMove as exc:
            print(f"  {exc.detail}")
