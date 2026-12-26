"""Run games: create them through the admin API, put a runner or bot in every non-human seat, and summarise.

A seat is "human", "llm", "bot:random" or "bot:heuristic". With a human seat, the human connects separately with
`cardcli join`, so the human's process never holds an agent's token.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from agents.adapters.openai_compat import OpenAICompatAdapter
from agents.config import AgentConfig
from agents.runner import SeatRunner, run_bot
from bots.heuristic import HeuristicBot
from bots.random_bot import RandomBot
from client.client import AdminClient, GameClient

BOTS = {"bot:random": RandomBot, "bot:heuristic": HeuristicBot}


def seats_for_game(seats: Sequence[str], index: int, rotate: bool) -> list[str]:
    """Duplicate format: each block of three games shares a seed, with the players rotated one seat each time."""
    if not rotate:
        return list(seats)
    shift = index % len(seats)
    return list(seats[-shift:] + seats[:-shift]) if shift else list(seats)


async def play_match(
    *,
    base_url: str,
    admin_token: str,
    seats: Sequence[str],
    games: int,
    config: dict[str, Any],
    agent_config: AgentConfig,
    data_dir: Path,
    seed: int | None = None,
    rotate: bool = False,
    concurrency: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
    model_factory: Callable[[AgentConfig], Any] = OpenAICompatAdapter,
    log: Callable[[str], None] = print,
    open_browser: bool = False,
) -> list[dict[str, Any]]:
    for label in seats:
        if label not in ("human", "llm", *BOTS):
            raise ValueError(f"unknown seat type {label!r}; use human, llm, bot:random or bot:heuristic")
    if "human" in seats and agent_config.min_turn_seconds == 0:
        agent_config = replace(agent_config, min_turn_seconds=3.0, turn_jitter_seconds=2.0)
    admin = AdminClient(base_url, admin_token, transport=transport)
    limit = asyncio.Semaphore(concurrency)
    model = model_factory(agent_config)

    async def one(index: int) -> dict[str, Any]:
        async with limit:
            game_seats = seats_for_game(seats, index, rotate)
            game_seed = None if seed is None else seed + (index // len(seats) if rotate else index)
            created = await admin.create_game(config=config, seats=game_seats, seed=game_seed)
            game_id = created["game_id"]
            log(f"game {game_id}: seats {game_seats}")
            clients, tasks = [], []
            for seat in created["seats"]:
                label = seat["label"]
                if label == "human":
                    _announce_human(base_url, game_id, seat, data_dir, log, open_browser)
                    continue
                client = GameClient(base_url, seat["token"], game_id, transport=transport)
                clients.append(client)
                if label == "llm":
                    runner = SeatRunner(client, model, agent_config, seat=seat["seat"], data_dir=data_dir,
                                        log=lambda m, g=game_id: log(f"  {g} {m}"))
                    tasks.append(runner.run())
                else:
                    tasks.append(run_bot(client, BOTS[label](seed=(game_seed or 0) * 3 + seat["seat"])))
            try:
                await asyncio.gather(*tasks)
                await _wait_until_over(admin.game(game_id))
            finally:
                for client in clients:
                    await client.close()
            result = (await admin.game(game_id).view(seat=0))["result"]
            log(f"game {game_id}: over, scores {result['scores']}, winners {result['winners']}")
            return {"game_id": game_id, "seats": game_seats, **result}

    try:
        return await asyncio.gather(*(one(i) for i in range(games)))
    finally:
        await admin.close()


async def _wait_until_over(admin_view: GameClient) -> None:
    try:
        async for item in admin_view.stream():
            if item["status"]["game_over"]:
                return
    finally:
        await admin_view.close()


def _announce_human(base_url: str, game_id: str, seat: dict[str, Any], data_dir: Path, log: Callable,
                    open_browser: bool = False) -> None:
    env = data_dir / "human.env"
    env.write_text(f"CARDCLI_URL={base_url}\nCARDCLI_GAME={game_id}\nCARDCLI_TOKEN={seat['token']}\n")
    env.chmod(0o600)
    # The token goes in the fragment: browsers never send it to the server, so it stays out of access logs.
    link = f"{base_url}/play/#game={game_id}&token={seat['token']}"
    log(f"game {game_id}: you are seat {seat['seat']}. Play in your browser:\n    {link}\n"
        f"  or in another terminal:\n    uv run cardcli join --env-file {env}")
    if open_browser:
        webbrowser.open(link)


def summarize(results: list[dict[str, Any]], trace_dir: Path) -> dict[str, Any]:
    """Per seat type: mean score; for model calls: validity, retries, fallbacks, truncation and latency."""
    scores: dict[str, list[float]] = {}
    for game in results:
        for label, score in zip(game["seats"], game["scores"]):
            scores.setdefault(label, []).append(score)
    records = []
    for game in results:
        for path in sorted((trace_dir / game["game_id"]).glob("seat*.jsonl")):
            records += [json.loads(line) for line in path.read_text().splitlines()]
    calls = [r for r in records if not r["validation"]["fallback"]]
    turns = {(r["game_id"], r["seq"], r["seat"]) for r in records}
    latencies = sorted(r["latency_ms"] for r in calls)
    completion = [r["usage"].get("completion_tokens", 0) for r in calls if r["usage"]]

    def pct(p: float) -> int:
        return latencies[min(len(latencies) - 1, int(p * len(latencies)))] if latencies else 0

    return {
        "games": len(results),
        "mean_score": {label: round(statistics.mean(v), 2) for label, v in scores.items()},
        "model_turns": len(turns),
        "model_calls": len(calls),
        "invalid_output_rate": round(sum(not r["validation"]["valid"] for r in calls) / len(calls), 3) if calls else 0,
        "first_try_valid_rate": round(
            sum(r["validation"]["valid"] and r["validation"]["attempt"] == 1 for r in calls) / len(turns), 3
        ) if turns else 0,
        "fallbacks": sum(r["validation"]["fallback"] for r in records),
        "reasoning_truncated": sum(r["validation"]["reasoning_truncated"] for r in calls),
        "latency_ms_p50": pct(0.5),
        "latency_ms_p95": pct(0.95),
        "completion_tokens_mean": round(statistics.mean(completion)) if completion else 0,
    }
