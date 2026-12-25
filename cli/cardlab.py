"""cardlab: operator commands — run the Board API, create games, run agents and bots, run matches, check the model.

Settings come from environment variables; config/local.env is loaded first if it exists (real env vars win).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import typer
import uvicorn

from agents.adapters.openai_compat import OpenAICompatAdapter
from agents.config import AgentConfig, load_env_file
from agents.match import BOTS, play_match, summarize
from agents.runner import SeatRunner, run_bot
from agents.smoke import run_checks
from client.client import DEFAULT_URL, AdminClient, GameClient
from server.app import create_app
from server.store import load_admin_token

app = typer.Typer(help="Operate Theory of AI Mind games.", no_args_is_help=True, add_completion=False)

URL = typer.Option(None, help="Board API URL [env: CARDLAB_URL]")
DATA = typer.Option(Path("data"), help="Data directory: event log, traces, tokens")
SET = typer.Option([], "--set", help="Game option, e.g. --set hands=6 --set kitty_order=pickup_first")


@app.callback()
def main(env_file: Path = typer.Option(Path("config/local.env"), help="KEY=VALUE settings file")) -> None:
    load_env_file(env_file)


def _url(url: str | None) -> str:
    return url or os.environ.get("CARDLAB_URL", DEFAULT_URL)


def _game_config(hands: int | None, options: list[str]) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for option in options:
        key, _, value = option.partition("=")
        try:
            config[key] = json.loads(value)
        except ValueError:
            config[key] = value
    if hands is not None:
        config["hands"] = hands
    return config


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8765, data: Path = DATA) -> None:
    """Run the Board API."""
    typer.echo(f"Board API on http://{host}:{port} (data in {data}/)")
    uvicorn.run(create_app(data), host=host, port=port, log_level="warning")


@app.command("new-game")
def new_game(seats: str = typer.Option("human,llm,llm", help="Comma-separated: human, llm, bot:random, bot:heuristic"),
             hands: int = typer.Option(None, help="Number of hands (keep a multiple of 3)"),
             seed: int = typer.Option(None), options: list[str] = SET, url: str = URL, data: Path = DATA) -> None:
    """Create a game and print each seat's token. Start its agents with `cardlab agent`."""

    async def go() -> None:
        async with AdminClient(_url(url), load_admin_token(data)) as admin:
            created = await admin.create_game(config=_game_config(hands, options), seats=seats.split(","), seed=seed)
        typer.echo(f"game {created['game_id']} (seed {created['seed']})")
        for seat in created["seats"]:
            typer.echo(f"  seat {seat['seat']} {seat['label']:<14} token {seat['token']}")

    asyncio.run(go())


@app.command()
def games(url: str = URL, data: Path = DATA) -> None:
    """List games."""

    async def go() -> None:
        async with AdminClient(_url(url), load_admin_token(data)) as admin:
            for game in await admin.list_games():
                state = "over" if game["game_over"] else game["phase"]
                typer.echo(f"{game['game_id']}  {','.join(game['seats']):<28} {state:<10} scores {game['scores']}")

    asyncio.run(go())


@app.command()
def agent(game: str = typer.Option(...), seat: int = typer.Option(...), token: str = typer.Option(...),
          url: str = URL, data: Path = DATA) -> None:
    """Run one LLM agent in one seat, as its own process."""

    async def go() -> None:
        config = AgentConfig.from_env()
        async with GameClient(_url(url), token, game) as client:
            await SeatRunner(client, OpenAICompatAdapter(config), config, seat=seat, data_dir=data).run()

    asyncio.run(go())


@app.command()
def bot(game: str = typer.Option(...), token: str = typer.Option(...),
        kind: str = typer.Option("bot:heuristic", help="bot:random or bot:heuristic"), url: str = URL) -> None:
    """Run one baseline bot in one seat."""

    async def go() -> None:
        async with GameClient(_url(url), token, game) as client:
            await run_bot(client, BOTS[kind]())

    asyncio.run(go())


@app.command()
def match(seats: str = typer.Option("llm,llm,bot:random", help="Comma-separated seat types"),
          games: int = typer.Option(1, help="Number of games"),
          hands: int = typer.Option(None, help="Hands per game (keep a multiple of 3)"),
          seed: int = typer.Option(None, help="Base seed (random if omitted)"),
          rotate: bool = typer.Option(False, help="Duplicate format: rotate players through seats on shared deals"),
          concurrency: int = typer.Option(None, help="Games at once [env: LLM_MAX_CONCURRENCY, default 1]"),
          options: list[str] = SET, url: str = URL, data: Path = DATA,
          serve: bool = typer.Option(None, help="Run the Board API in this process (default: if none is running)")) -> None:
    """Play games with agents and bots in the seats; with a `human` seat, prints how to join."""
    base_url = _url(url)
    config = _game_config(hands, options)
    agent_config = AgentConfig.from_env()
    parallel = concurrency or int(os.environ.get("LLM_MAX_CONCURRENCY", "1"))

    async def go() -> None:
        server, task = None, None
        if serve or (serve is None and not await _reachable(base_url)):
            parsed = httpx.URL(base_url)
            server = uvicorn.Server(uvicorn.Config(create_app(data), host=parsed.host, port=parsed.port or 80,
                                                   log_level="warning"))
            task = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.05)
            typer.echo(f"Board API running in this process at {base_url}")
        try:
            results = await play_match(base_url=base_url, admin_token=load_admin_token(data), seats=seats.split(","),
                                       games=games, config=config, agent_config=agent_config, data_dir=data,
                                       seed=seed, rotate=rotate, concurrency=parallel, log=typer.echo)
        finally:
            if server:
                server.should_exit = True
                await task
        summary = summarize(results, data / "traces")
        out = data / "matches" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "games": results, "agent_config": agent_config.__dict__}, indent=2))
        typer.echo(json.dumps(summary, indent=2))
        typer.echo(f"saved {out}")

    asyncio.run(go())


@app.command("smoke-model")
def smoke_model() -> None:
    """Check the model server: reasoning, structured output, logprobs, seeds, concurrency (§6.2, step S3)."""
    config = AgentConfig.from_env()
    typer.echo(f"model {config.model} at {config.base_url}")
    results = asyncio.run(run_checks(config, typer.echo))
    raise typer.Exit(0 if all(results.values()) else 1)


async def _reachable(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.0) as http:
            return (await http.get(f"{url}/health")).status_code == 200
    except httpx.HTTPError:
        return False
