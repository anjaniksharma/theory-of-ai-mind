"""The trusted harness around an untrusted model: one seat, one structured request per turn (ARCHITECTURE.md §5).

The model never gets tools, files or the network. It receives text and returns JSON; this runner does the rest.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from agents.adapters.openai_compat import ModelReply
from agents.config import AgentConfig
from agents.prompts import history_for, retry_prompt, system_prompt, turn_prompt, uses_scratchpad
from agents.turns import display_space, parse_turn, turn_schema, turn_seed
from bots.heuristic import HeuristicBot
from client.client import GameClient, IllegalMove
from engine.core import Action, action_space_from_dict
from engine.games import get_game


class Model(Protocol):
    def params(self, messages: list[dict[str, str]], schema: dict[str, Any], seed: int) -> dict[str, Any]: ...

    async def complete(self, params: dict[str, Any]) -> ModelReply: ...


class Tracer:
    """One JSONL file per seat per game, so runners in different processes never interleave writes."""

    def __init__(self, trace_dir: Path, game_id: str, seat: int):
        self.path = trace_dir / game_id / f"seat{seat}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")


class SeatRunner:
    def __init__(self, client: GameClient, model: Model, config: AgentConfig, *, seat: int, label: str = "llm",
                 data_dir: Path = Path("data"), fallback: Any = None, log: Callable[[str], None] = print):
        self.client = client
        self.model = model
        self.config = config
        self.seat = seat
        self.label = label
        self.data_dir = data_dir
        self.fallback = fallback or HeuristicBot(seed=seat)
        self.log = log
        self.tracer = Tracer(data_dir / "traces", client.game_id, seat)
        self.scratchpad = ""
        self.rng = random.Random(seat)

    async def run(self) -> None:
        view = await self.client.view()
        self.game = get_game(view["game"])
        self.system = system_prompt(await self.client.rules(), self.config)
        while True:
            status = await self.client.wait(timeout=30)
            if status["game_over"]:
                return
            if not status["is_my_turn"]:
                continue
            view = await self.client.view()
            if view["action_space"] is None:
                continue
            started = time.monotonic()
            await self.take_turn(view)
            await self._pad(started)

    async def take_turn(self, view: dict[str, Any]) -> None:
        space = action_space_from_dict(view["action_space"])
        shown = display_space(space)  # what the model sees and is constrained to; replies are parsed against `space`
        schema = turn_schema(shown, self.config.turn_schema, with_scratchpad=uses_scratchpad(self.config))
        state_text = self.game.render(view, history_for(self.config))
        facts = self.game.facts(view) if self.config.turn_facts else []
        base = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": turn_prompt(state_text, facts, self.scratchpad, shown.to_dict(), self.config)},
        ]
        key = f"{self.seat}:{view['seq']}"
        error: str | None = None
        for attempt in range(1, self.config.max_attempts + 1):
            messages = base if error is None else [*base, {"role": "user", "content": retry_prompt(error)}]
            params = self.model.params(messages, schema, turn_seed(self.client.game_id, view["seq"], self.seat, attempt))
            reply = await self.model.complete(params)
            if reply.error:
                parsed, action, error = None, None, reply.error
            else:
                parsed, action, error = parse_turn(reply.content, space)
            if action is not None:
                try:
                    await self.client.act(action, idempotency_key=key)
                except IllegalMove as exc:
                    action, error = None, exc.detail
            scratchpad_truncated = self._remember(parsed) if action is not None else False
            self.tracer.write(self._record(view, params, reply, parsed, action, attempt, error, scratchpad_truncated))
            if action is not None:
                self.log(f"seat {self.seat}: {action.kind} {action.value} (attempt {attempt}, {reply.latency_ms} ms)")
                return
            self.log(f"seat {self.seat}: attempt {attempt} rejected: {error}")
        action = self.fallback.choose(view, space)
        await self.client.act(action, idempotency_key=f"{key}:fallback")
        self.tracer.write(self._record(view, None, None, None, action, None, None, False, fallback=True))
        self.log(f"seat {self.seat}: fallback {action.kind} {action.value}")

    def _remember(self, parsed: dict[str, Any] | None) -> bool:
        if not uses_scratchpad(self.config) or not parsed or not isinstance(parsed.get("scratchpad"), str):
            return False
        notes = parsed["scratchpad"]
        truncated = len(notes) > self.config.scratchpad_max_chars
        self.scratchpad = notes[: self.config.scratchpad_max_chars]
        path = self.data_dir / "scratchpads" / self.client.game_id / f"seat{self.seat}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.scratchpad)
        return truncated

    def _record(self, view: dict[str, Any], params: dict[str, Any] | None, reply: ModelReply | None,
                parsed: dict[str, Any] | None, action: Action | None, attempt: int | None, error: str | None,
                scratchpad_truncated: bool, fallback: bool = False) -> dict[str, Any]:
        c = self.config
        return {
            "game_id": self.client.game_id,
            "hand": view.get("hand_no"),
            "seq": view["seq"],
            "seat": self.seat,
            "phase": view["phase"],
            "player": self.label,
            "model_alias": c.model,
            "checkpoint": c.checkpoint,
            "engine": c.engine,
            "conditions": {
                "memory_mode": c.memory_mode,
                "turn_schema": c.turn_schema,
                "turn_facts": c.turn_facts,
                "thinking": c.enable_thinking,
                "structured_output": c.structured_output,
            },
            "request": None if params is None else {
                "messages": params["messages"],
                "params": {k: v for k, v in params.items() if k != "messages"},
            },
            "response": None if reply is None else {
                "reasoning": reply.reasoning,
                "content": reply.content,
                "finish_reason": reply.finish_reason,
                "logprobs": reply.logprobs,
                "error": reply.error,
            },
            "parsed": parsed,
            "action": action.to_dict() if action else None,
            "validation": {
                "attempt": attempt,
                "valid": action is not None and not fallback,
                "error": error,
                "fallback": fallback,
                "reasoning_truncated": bool(reply and reply.finish_reason == "length" and action is None),
                "scratchpad_truncated": scratchpad_truncated,
            },
            "usage": reply.usage if reply else {},
            "latency_ms": reply.latency_ms if reply else 0,
            "time": datetime.now(UTC).isoformat(),
        }

    async def _pad(self, started: float) -> None:
        """When a human is seated, every agent turn takes about as long, whatever the difficulty (§3.1)."""
        target = self.config.min_turn_seconds + self.rng.uniform(0, self.config.turn_jitter_seconds)
        remaining = target - (time.monotonic() - started)
        if remaining > 0:
            await asyncio.sleep(remaining)


async def run_bot(client: GameClient, bot: Any) -> None:
    """A baseline bot in a seat, through exactly the same API as everyone else."""
    while True:
        status = await client.wait(timeout=30)
        if status["game_over"]:
            return
        if not status["is_my_turn"]:
            continue
        view = await client.view()
        if view["action_space"] is not None:
            await client.act(bot.choose(view, action_space_from_dict(view["action_space"])),
                             idempotency_key=f"bot:{view['seq']}")
