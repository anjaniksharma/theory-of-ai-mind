"""Typed action spaces: a game declares what a seat may do, and everything else (validation, random bots, the JSON
schema an LLM is constrained to) is derived from that declaration.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.core.cards import parse_card, parse_suit

Value = str | int | tuple[str, ...]


@dataclass(frozen=True)
class Action:
    kind: str
    value: Value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Action:
        value = data.get("value")
        if isinstance(value, list):
            value = tuple(value)
        return cls(kind=str(data.get("kind")), value=value)

    def to_dict(self) -> dict[str, Any]:
        value = list(self.value) if isinstance(self.value, tuple) else self.value
        return {"kind": self.kind, "value": value}


class ActionSpace:
    """Base for the shapes a decision can take. Subclasses are frozen dataclasses with `kind`, `note`, `context`."""

    kind: str
    note: str
    context: Mapping[str, Any]

    def validate(self, action: Action) -> str | None:
        """Return why the action is illegal, in words a player (or model) can act on, or None if it is legal."""
        if action.kind != self.kind:
            return f"expected a '{self.kind}' action, got '{action.kind}'"
        return self._validate_value(action.value)

    def json_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"kind": {"const": self.kind}, "value": self._value_schema()},
            "required": ["kind", "value"],
            "additionalProperties": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, **self._shape(), "note": self.note, "context": dict(self.context)}

    def sample(self, rng: random.Random) -> Action:
        raise NotImplementedError

    def coerce(self, raw: Any) -> Any:
        """Leniently map typed or model-written input ("qs", "10h", "hearts", a lone card for k=1) onto the exact
        option strings. The result still goes through `validate`; this only fixes spelling and shape."""
        return raw

    def _match_option(self, raw: Any, options: Sequence[str]) -> Any:
        if not isinstance(raw, str):
            return raw
        text = raw.strip()
        for candidate in (text, text.upper()):
            if candidate in options:
                return candidate
        for parse in (parse_card, parse_suit):
            try:
                parsed = parse(text)
            except ValueError:
                continue
            if parsed in options:
                return parsed
        return text

    def _validate_value(self, value: Any) -> str | None:
        raise NotImplementedError

    def _value_schema(self) -> dict[str, Any]:
        raise NotImplementedError

    def _shape(self) -> dict[str, Any]:
        raise NotImplementedError

    def _reject(self, problem: str, legal: Sequence[str] = ()) -> str:
        message = f"{problem} ({self.note})" if self.note else problem
        return f"{message}; legal: {', '.join(legal)}" if legal else message


@dataclass(frozen=True)
class ChooseOne(ActionSpace):
    kind: str
    options: tuple[str, ...]
    note: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)

    def sample(self, rng: random.Random) -> Action:
        return Action(self.kind, rng.choice(self.options))

    def coerce(self, raw: Any) -> Any:
        if isinstance(raw, (list, tuple)) and len(raw) == 1:
            raw = raw[0]
        return self._match_option(raw, self.options)

    def _validate_value(self, value: Any) -> str | None:
        if not isinstance(value, str) or value not in self.options:
            return self._reject(f"{value!r} is not a legal {self.kind}", self.options)
        return None

    def _value_schema(self) -> dict[str, Any]:
        return {"enum": list(self.options)}

    def _shape(self) -> dict[str, Any]:
        return {"type": "choose_one", "options": list(self.options)}


@dataclass(frozen=True)
class ChooseK(ActionSpace):
    kind: str
    options: tuple[str, ...]
    k: int
    note: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)

    def sample(self, rng: random.Random) -> Action:
        return Action(self.kind, tuple(rng.sample(self.options, self.k)))

    def coerce(self, raw: Any) -> Any:
        if isinstance(raw, str):
            raw = raw.replace(",", " ").split()
        if not isinstance(raw, (list, tuple)):
            return raw
        return tuple(self._match_option(v, self.options) for v in raw)

    def _validate_value(self, value: Any) -> str | None:
        if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
            return self._reject(f"expected a list of {self.k} card(s) for {self.kind}")
        if len(value) != self.k:
            return self._reject(f"expected exactly {self.k} choice(s) for {self.kind}, got {len(value)}")
        if len(set(value)) != len(value):
            return self._reject(f"choices for {self.kind} must be distinct")
        illegal = [v for v in value if v not in self.options]
        if illegal:
            return self._reject(f"not legal for {self.kind}: {', '.join(illegal)}", self.options)
        return None

    def _value_schema(self) -> dict[str, Any]:
        return {
            "type": "array",
            "items": {"enum": list(self.options)},
            "minItems": self.k,
            "maxItems": self.k,
            "uniqueItems": True,
        }

    def _shape(self) -> dict[str, Any]:
        return {"type": "choose_k", "options": list(self.options), "k": self.k}


@dataclass(frozen=True)
class ChooseInt(ActionSpace):
    kind: str
    lo: int
    hi: int
    note: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)

    def sample(self, rng: random.Random) -> Action:
        return Action(self.kind, rng.randint(self.lo, self.hi))

    def coerce(self, raw: Any) -> Any:
        if isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
            return int(raw.strip())
        return raw

    def _validate_value(self, value: Any) -> str | None:
        if isinstance(value, bool) or not isinstance(value, int) or not self.lo <= value <= self.hi:
            return self._reject(f"{value!r} is not a legal {self.kind}; choose a whole number {self.lo}–{self.hi}")
        return None

    def _value_schema(self) -> dict[str, Any]:
        return {"type": "integer", "minimum": self.lo, "maximum": self.hi}

    def _shape(self) -> dict[str, Any]:
        return {"type": "choose_int", "lo": self.lo, "hi": self.hi}


def action_space_from_dict(data: Mapping[str, Any]) -> ActionSpace:
    """Inverse of `ActionSpace.to_dict`, for clients that receive the action space over HTTP."""
    common = {"kind": data["kind"], "note": data.get("note", ""), "context": dict(data.get("context") or {})}
    shape = data["type"]
    if shape == "choose_one":
        return ChooseOne(options=tuple(data["options"]), **common)
    if shape == "choose_k":
        return ChooseK(options=tuple(data["options"]), k=int(data["k"]), **common)
    if shape == "choose_int":
        return ChooseInt(lo=int(data["lo"]), hi=int(data["hi"]), **common)
    raise ValueError(f"unknown action space type {shape!r}")
