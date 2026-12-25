"""cardcli: the player's terminal client (ARCHITECTURE.md §4.5). It sees exactly what an agent runner sees.

Connection settings come from options, CARDCLI_URL / CARDCLI_GAME / CARDCLI_TOKEN, or --env-file.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from agents.config import load_env_file
from cli.interactive import join as join_game
from cli.interactive import legal_text
from client.client import DEFAULT_URL, ApiError, GameClient
from engine.core import Action, action_space_from_dict
from engine.core.cards import pretty
from engine.core.events import Event
from engine.games import get_game

app = typer.Typer(help="Play a seat in a Theory of AI Mind card game.", no_args_is_help=True, add_completion=False)


@dataclass
class Settings:
    url: str
    game: str
    token: str
    as_json: bool


@app.callback()
def main(
    ctx: typer.Context,
    url: str = typer.Option(None, help="Board API URL [env: CARDCLI_URL]"),
    game: str = typer.Option(None, help="Game id [env: CARDCLI_GAME]"),
    token: str = typer.Option(None, help="Your seat token [env: CARDCLI_TOKEN]"),
    env_file: Path = typer.Option(None, help="File with CARDCLI_URL, CARDCLI_GAME and CARDCLI_TOKEN lines"),
    as_json: bool = typer.Option(False, "--json", help="Print raw JSON instead of text"),
) -> None:
    if env_file:
        load_env_file(env_file)
    ctx.obj = Settings(
        url=url or os.environ.get("CARDCLI_URL", DEFAULT_URL),
        game=game or os.environ.get("CARDCLI_GAME", ""),
        token=token or os.environ.get("CARDCLI_TOKEN", ""),
        as_json=as_json,
    )


def _run(ctx: typer.Context, work: Callable[[GameClient, Settings], Awaitable[None]]) -> None:
    settings: Settings = ctx.obj
    if not settings.game or not settings.token:
        raise typer.BadParameter("set the game id and seat token (--game/--token, CARDCLI_* or --env-file)")

    async def go() -> None:
        async with GameClient(settings.url, settings.token, settings.game) as client:
            await work(client, settings)

    try:
        asyncio.run(go())
    except ApiError as exc:
        typer.echo(exc.detail, err=True)
        raise typer.Exit(1) from None


def _emit(settings: Settings, data: Any, text: str) -> None:
    typer.echo(json.dumps(data, indent=2) if settings.as_json else text)


@app.command()
def status(ctx: typer.Context) -> None:
    """The current situation: hand, trick, scores, and your options if it is your turn."""

    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        text = get_game(view["game"]).render(view, "recent", pretty=True)
        if view["action_space"]:
            text += "\n" + legal_text(view["action_space"])
        elif not view["game_over"]:
            text += f"\nWaiting for seat(s) {', '.join(map(str, view['to_act']))} ({view['phase']})."
        _emit(settings, view, text)

    _run(ctx, work)


@app.command()
def hand(ctx: typer.Context) -> None:
    """Your cards."""

    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        _emit(settings, view["my_hand"], " ".join(pretty(c) for c in view["my_hand"]) or "(no cards)")

    _run(ctx, work)


@app.command()
def history(ctx: typer.Context) -> None:
    """Everything so far: this hand's tricks and every previous hand."""

    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        _emit(settings, view, get_game(view["game"]).render(view, "full", pretty=True))

    _run(ctx, work)


@app.command()
def private(ctx: typer.Context) -> None:
    """Private events this hand: cards passed and returned, your discards, kitty cards shown to you."""

    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        game = get_game(view["game"])
        lines = [game.describe(Event(-1, e["type"], {k: v for k, v in e.items() if k != "type"}, None), view["seat"])
                 for e in view.get("private", [])]
        _emit(settings, view.get("private", []), "\n".join(lines) or "(nothing private this hand)")

    _run(ctx, work)


@app.command()
def legal(ctx: typer.Context) -> None:
    """What you may do now."""

    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        space = view["action_space"]
        _emit(settings, space, legal_text(space) if space else "Not your turn.")

    _run(ctx, work)


def _submit(ctx: typer.Context, kind: str | None, values: list[str]) -> None:
    async def work(client: GameClient, settings: Settings) -> None:
        view = await client.view()
        raw: Any = " ".join(values)
        if view["action_space"]:
            space = action_space_from_dict(view["action_space"])
            action = Action(kind or space.kind, space.coerce(raw))
        else:
            action = Action(kind or "", raw)  # not our turn: let the server explain
        result = await client.act(action)
        _emit(settings, result, "\n".join(e["text"] for e in result["events"]))

    _run(ctx, work)


@app.command()
def play(ctx: typer.Context, card: str) -> None:
    """Play a card, e.g. `cardcli play QS`."""
    _submit(ctx, "play", [card])


@app.command()
def give(ctx: typer.Context, cards: list[str]) -> None:
    """Give unwanted cards when passing, e.g. `cardcli give 2C 7D`."""
    _submit(ctx, "give", cards)


@app.command()
def trump(ctx: typer.Context, suit: str) -> None:
    """Name trumps as dealer, e.g. `cardcli trump hearts`."""
    _submit(ctx, "trump", [suit])


@app.command()
def discard(ctx: typer.Context, cards: list[str]) -> None:
    """Discard four cards as dealer."""
    _submit(ctx, "discard", cards)


@app.command()
def act(ctx: typer.Context, kind: str, values: list[str]) -> None:
    """Any action, e.g. `cardcli act give 2C 7D`."""
    _submit(ctx, kind, values)


@app.command()
def wait(ctx: typer.Context, timeout: float = typer.Option(3600, help="Give up after this many seconds")) -> None:
    """Block until it is your turn (or the game ends), then show the situation."""

    async def work(client: GameClient, settings: Settings) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            result = await client.wait(timeout=min(30.0, deadline - loop.time()))
            if result["is_my_turn"] or result["game_over"]:
                break
        view = await client.view()
        text = get_game(view["game"]).render(view, "recent", pretty=True)
        if view["action_space"]:
            text += "\n" + legal_text(view["action_space"])
        _emit(settings, view, text)

    _run(ctx, work)


@app.command()
def log(ctx: typer.Context, after: int = typer.Option(-1, help="Only events after this sequence number")) -> None:
    """Events you have seen, one line each."""

    async def work(client: GameClient, settings: Settings) -> None:
        items = await client.log(after_seq=after)
        _emit(settings, items, "\n".join(f"{i['seq']:>4}  {i['text']}" for i in items))

    _run(ctx, work)


@app.command()
def rules(ctx: typer.Context) -> None:
    """The rules for this game's configuration."""

    async def work(client: GameClient, settings: Settings) -> None:
        text = await client.rules()
        _emit(settings, {"text": text}, text)

    _run(ctx, work)


@app.command()
def join(ctx: typer.Context, env_file: Path = typer.Option(None, help="Same as the global --env-file")) -> None:
    """Play the whole game interactively in this terminal."""
    if env_file:  # accepted here too, since `cardcli join --env-file …` is what people type
        load_env_file(env_file)
        settings: Settings = ctx.obj
        settings.url = os.environ.get("CARDCLI_URL", settings.url)
        settings.game = settings.game or os.environ.get("CARDCLI_GAME", "")
        settings.token = settings.token or os.environ.get("CARDCLI_TOKEN", "")

    async def work(client: GameClient, settings: Settings) -> None:
        await join_game(client)

    _run(ctx, work)
