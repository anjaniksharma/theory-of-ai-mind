"""The per-turn contract with the model (ARCHITECTURE.md §5.2): the JSON schema it must fill, and lenient parsing of
what comes back. Game-agnostic: everything game-specific arrives through the action space."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any

from engine.core import Action, ActionSpace
from engine.core.cards import display_code

_LOCATION_MAP = {"type": "object", "additionalProperties": {"type": "object", "additionalProperties": {"type": "number"}}}
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


# JSON-schema keys the serving grammar engine rejects (vllm-metal 0.35: "Unimplemented keys: uniqueItems"). They are
# dropped from what the model is constrained to; the runner still validates the full rules locally.
UNSUPPORTED_SCHEMA_KEYS = frozenset({"uniqueItems"})


def without_unsupported(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: without_unsupported(v) for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(schema, list):
        return [without_unsupported(v) for v in schema]
    return schema


def display_space(space: ActionSpace) -> ActionSpace:
    """The action space as the model sees it: card options in prompt notation (tens as "10C"). Replies are parsed
    against the original space, whose `coerce` maps them back."""
    if not hasattr(space, "options"):
        return space
    return dataclasses.replace(space, options=tuple(display_code(o) for o in space.options))


def turn_schema(space: ActionSpace, level: str, with_scratchpad: bool = True) -> dict[str, Any]:
    properties: dict[str, Any] = {"rationale": {"type": "string"}, "action": without_unsupported(space.json_schema())}
    if with_scratchpad:
        properties["scratchpad"] = {"type": "string"}
    if level in ("beliefs", "full"):
        properties["beliefs"] = _LOCATION_MAP
    if level == "full":
        properties["second_order"] = _LOCATION_MAP
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def split_reasoning(content: str | None, reasoning: str | None) -> tuple[str | None, str | None]:
    """Return (reasoning, content). Servers without a reasoning parser leave <think> blocks inside the content."""
    if reasoning or not content or "<think>" not in content:
        return reasoning, content
    thoughts = "\n".join(m.strip() for m in _THINK.findall(content))
    rest = _THINK.sub("", content)
    if "<think>" in rest:  # unterminated: the model ran out of tokens while thinking
        before, _, after = rest.partition("<think>")
        return (thoughts + "\n" + after).strip(), before.strip() or None
    return thoughts or None, rest.strip() or None


def extract_json(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except ValueError:
            return None
    return data if isinstance(data, dict) else None


def parse_turn(content: str | None, space: ActionSpace) -> tuple[dict[str, Any] | None, Action | None, str | None]:
    """Return (parsed reply, legal action or None, error or None)."""
    data = extract_json(content)
    if data is None:
        return None, None, "the reply was not a JSON object"
    raw = data.get("action")
    if not isinstance(raw, dict):
        return data, None, 'the reply has no "action" object with "kind" and "value"'
    action = Action(str(raw.get("kind") or space.kind), space.coerce(raw.get("value")))
    error = space.validate(action)
    return data, (None if error else action), error


def turn_seed(game_id: str, seq: int, seat: int, attempt: int, sample: int = 0) -> int:
    """Deterministic per-request seed, so any turn can be re-sampled on purpose (§9.3, §9.4)."""
    digest = hashlib.sha256(f"{game_id}:{seq}:{seat}:{attempt}:{sample}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
