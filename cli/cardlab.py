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
SHUTDOWN_GRACE = 2  # seconds; open event streams never finish on their own, so don't wait for them on Ctrl+C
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
    uvicorn.run(create_app(data), host=host, port=port, log_level="warning", timeout_graceful_shutdown=SHUTDOWN_GRACE)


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
          serve: bool = typer.Option(None, help="Run the Board API in this process (default: if none is running)"),
          open_browser: bool = typer.Option(False, "--open", help="Open the Play screen for a human seat")) -> None:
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
                                                   log_level="warning", timeout_graceful_shutdown=SHUTDOWN_GRACE))
            task = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.05)
            typer.echo(f"Board API running in this process at {base_url}")
        elif "human" in seats.split(",") and not await _has_play_screen(base_url):
            typer.echo(f"The Board API already running at {base_url} has no Play screen (it was started before the "
                       f"web UI existed). Stop it with `pkill -f \"cardlab serve\"` and run this command again.",
                       err=True)
            raise typer.Exit(1)
        try:
            results = await play_match(base_url=base_url, admin_token=load_admin_token(data), seats=seats.split(","),
                                       games=games, config=config, agent_config=agent_config, data_dir=data,
                                       seed=seed, rotate=rotate, concurrency=parallel, log=typer.echo,
                                       open_browser=open_browser)
            summary = summarize(results, data / "traces")
            out = data / "matches" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"summary": summary, "games": results, "agent_config": agent_config.__dict__},
                                      indent=2))
            typer.echo(json.dumps(summary, indent=2))
            typer.echo(f"saved {out}")
            if server and "human" in seats.split(","):
                # The last moves land in milliseconds; stopping now would cut the human off before the final trick
                # and the results reach their screen.
                typer.echo(f"Game over. The Play screen stays up at {base_url}/play/ — press Ctrl+C to stop.")
                await task  # uvicorn handles Ctrl+C itself and stops the server, which ends this wait
        finally:
            if server:
                server.should_exit = True
                await task

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        typer.echo("stopped")


@app.command()
def watch(game: str = typer.Option(None, help="Game id (default: the game whose traces changed most recently)"),
          full: bool = typer.Option(False, help="Print whole reasoning instead of the first 800 characters"),
          data: Path = DATA) -> None:
    """Follow the agents' reasoning live, one turn at a time as each model call finishes.

    The reasoning names the agents' own cards, so watching a game you are playing in gives their hands away.
    """
    root = data / "traces"
    if game is None:
        games = sorted((d for d in root.glob("*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
        if not games:
            raise typer.BadParameter(f"no traces in {root} yet")
        game = games[0].name
    typer.echo(f"Watching agent reasoning in {game} (Ctrl+C to stop). It reveals the agents' cards.\n")
    offsets: dict[Path, int] = {}
    try:
        while True:
            fresh = []
            for path in sorted((root / game).glob("seat*.jsonl")):
                with path.open() as f:
                    f.seek(offsets.get(path, 0))
                    chunk = f.read()
                complete = chunk[: chunk.rfind("\n") + 1]  # leave a half-written line for the next pass
                offsets[path] = offsets.get(path, 0) + len(complete.encode())
                fresh += [json.loads(line) for line in complete.splitlines() if line.strip()]
            for record in sorted(fresh, key=lambda r: (r["seq"], r["seat"], r["validation"]["attempt"] or 99)):
                typer.echo(_format_turn(record, full))
            time.sleep(0.5)
    except KeyboardInterrupt:
        typer.echo("stopped")


def _format_turn(record: dict[str, Any], full: bool) -> str:
    v = record["validation"]
    where = f"seat {record['seat']} · hand {record['hand']} · {record['phase']}"
    if v["fallback"]:
        return typer.style(f"── {where} · fallback: the heuristic bot played {record['action']['value']}\n", bold=True)
    outcome = f"played {record['action']['value']}" if v["valid"] else f"rejected (attempt {v['attempt']}): {v['error']}"
    header = typer.style(f"── {where} · {record['latency_ms'] / 1000:.1f}s · {outcome}", bold=True)
    reasoning = ((record.get("response") or {}).get("reasoning") or "(no reasoning returned)").strip()
    if not full and len(reasoning) > 800:
        reasoning = reasoning[:800] + " …"
    rationale = ((record.get("parsed") or {}).get("rationale") or "").strip()
    lines = [header, reasoning]
    if rationale:
        lines.append(typer.style(f"stated rationale: {rationale}", dim=True))
    return "\n".join(lines) + "\n"


@app.command("smoke-model")
def smoke_model() -> None:
    """Check the model server: reasoning, structured output, logprobs, seeds, concurrency (§6.2, step S3)."""
    config = AgentConfig.from_env()
    typer.echo(f"model {config.model} at {config.base_url}")
    results = asyncio.run(run_checks(config, typer.echo))
    raise typer.Exit(0 if all(results.values()) else 1)


async def _has_play_screen(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as http:
            return (await http.get(f"{url}/play/")).status_code == 200
    except httpx.HTTPError:
        return False


async def _reachable(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.0) as http:
            return (await http.get(f"{url}/health")).status_code == 200
    except httpx.HTTPError:
        return False
