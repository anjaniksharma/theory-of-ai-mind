"""Model-server checks for the smoke test (ARCHITECTURE.md §6.2 "to verify", step S3). Each prints PASS or FAIL."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from agents.adapters.openai_compat import OpenAICompatAdapter
from agents.config import AgentConfig
from agents.turns import without_unsupported
from engine.core import ChooseK, ChooseOne

PROMPT = [{"role": "user", "content": "In one short sentence: which card is higher in poker, a king or a queen?"}]


async def run_checks(config: AgentConfig, report: Callable[[str], None] = print) -> dict[str, bool]:
    plain = OpenAICompatAdapter(config)
    results: dict[str, bool] = {}

    def outcome(name: str, ok: bool, detail: str) -> None:
        results[name] = ok
        report(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # 1. The reasoning parser separates <think> text from the answer.
    no_schema = OpenAICompatAdapter(replace(config, structured_output=False))
    reply = await no_schema.complete(no_schema.params(PROMPT, {}, seed=1))
    ok = bool(reply.reasoning) and bool(reply.content) and "<think>" not in (reply.content or "")
    outcome("reasoning separated", ok, _brief(reply, f"reasoning {len(reply.reasoning or '')} chars"))

    # 2. Structured output still constrains the answer while thinking is on.
    space = ChooseOne("play", ("AS", "KD", "7C"))
    schema = {"type": "object", "properties": {"action": space.json_schema()}, "required": ["action"],
              "additionalProperties": False}
    messages = [{"role": "user", "content": "Pick a card to play. Reply as JSON: {\"action\": {\"kind\": \"play\", "
                                            "\"value\": <one of AS, KD, 7C>}}"}]
    reply = await plain.complete(plain.params(messages, schema, seed=2))
    value = _value(reply)
    outcome("structured output with reasoning", value in space.options and bool(reply.reasoning),
            _brief(reply, f"value={value!r}"))

    # 3. Multi-card choice, with the schema exactly as the runner sends it (unsupported keys removed).
    space_k = ChooseK("discard", ("2C", "3C", "4D", "5D", "AS"), 2)
    schema_k = {"type": "object", "properties": {"action": without_unsupported(space_k.json_schema())},
                "required": ["action"], "additionalProperties": False}
    messages = [{"role": "user", "content": "Discard two different cards from 2C 3C 4D 5D AS. Reply as JSON: "
                                            "{\"action\": {\"kind\": \"discard\", \"value\": [two cards]}}"}]
    reply = await plain.complete(plain.params(messages, schema_k, seed=3))
    value = _value(reply)
    ok = isinstance(value, list) and len(value) == 2 and len(set(value)) == 2
    outcome("multi-card actions", ok, _brief(reply, f"value={value!r}"))

    # 4. Logprobs are returned.
    with_logprobs = OpenAICompatAdapter(replace(config, logprobs=True))
    reply = await with_logprobs.complete(with_logprobs.params(PROMPT, {}, seed=4))
    outcome("logprobs", bool(reply.logprobs and reply.logprobs.get("content")),
            _brief(reply, f"{len((reply.logprobs or {}).get('content') or [])} token entries"))

    # 5. The same seed reproduces the same answer.
    first = await no_schema.complete(no_schema.params(PROMPT, {}, seed=42))
    second = await no_schema.complete(no_schema.params(PROMPT, {}, seed=42))
    same = (first.content, first.reasoning) == (second.content, second.reasoning) and first.error is None
    outcome("per-request seed determinism", same, "identical" if same else "outputs differ")

    # 6. Concurrent requests are served in parallel.
    started = time.perf_counter()
    await no_schema.complete(no_schema.params(PROMPT, {}, seed=5))
    single = time.perf_counter() - started
    started = time.perf_counter()
    replies = await asyncio.gather(*(no_schema.complete(no_schema.params(PROMPT, {}, seed=10 + i)) for i in range(4)))
    four = time.perf_counter() - started
    ok = all(r.error is None for r in replies) and four < single * 3.5
    outcome("concurrent requests", ok, f"1 request {single:.1f}s, 4 in parallel {four:.1f}s")
    return results


def _value(reply: Any) -> Any:
    try:
        return json.loads(reply.content or "")["action"]["value"]
    except (ValueError, KeyError, TypeError):
        return None


def _brief(reply: Any, detail: str) -> str:
    if reply.error:
        return reply.error[:200]
    return f"{detail}; {reply.latency_ms} ms; finish={reply.finish_reason}"
