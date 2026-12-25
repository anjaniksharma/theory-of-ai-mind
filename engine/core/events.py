"""Events are the single source of truth. Each one says exactly which seats may see it.

`visible_to` is None for public events, a set of seats for private ones, and the empty set for ground truth that no
seat may see (for example the kitty before it is picked up).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Visibility = frozenset[int] | None

PUBLIC: Visibility = None
NOBODY: Visibility = frozenset()


def only(*seats: int) -> frozenset[int]:
    return frozenset(seats)


@dataclass(frozen=True)
class Draft:
    """An event proposed by a game, before the session assigns its sequence number."""

    type: str
    payload: dict[str, Any]
    visible_to: Visibility = PUBLIC


@dataclass(frozen=True)
class Event:
    seq: int
    type: str
    payload: dict[str, Any]
    visible_to: Visibility

    def visible(self, seat: int) -> bool:
        return self.visible_to is None or seat in self.visible_to

    def to_dict(self) -> dict[str, Any]:
        visibility = "public" if self.visible_to is None else sorted(self.visible_to)
        return {"seq": self.seq, "type": self.type, "payload": self.payload, "visible_to": visibility}
