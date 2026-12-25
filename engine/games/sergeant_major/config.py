"""Variant options for Sergeant Major. Defaults follow Pagat, except the ending (see `end`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

KITTY_ORDERS = ("discard_first", "pickup_first")
ENDINGS = ("fixed_hands", "tricks_in_hand")


@dataclass(frozen=True)
class SergeantMajorConfig:
    kitty_order: str = "discard_first"  # Pagat: discard four face down, then take the kitty
    ace: str = "high"
    end: str = "fixed_hands"  # experiments use a fixed, rotation-balanced number of hands
    hands: int = 3  # for end == "fixed_hands"; keep it a multiple of 3 so every seat plays every target
    win_tricks: int = 12  # for end == "tricks_in_hand" (Pagat: 12; the all-tricks variant: 16)
    max_hands: int = 60  # safety cap, since weak players may never reach win_tricks
    first_dealer: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SergeantMajorConfig:
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown Sergeant Major options: {sorted(unknown)}")
        config = cls(**data)
        config._check()
        return config

    @property
    def ace_high(self) -> bool:
        return self.ace == "high"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _check(self) -> None:
        if self.kitty_order not in KITTY_ORDERS:
            raise ValueError(f"kitty_order must be one of {KITTY_ORDERS}")
        if self.ace not in ("high", "low"):
            raise ValueError("ace must be 'high' or 'low'")
        if self.end not in ENDINGS:
            raise ValueError(f"end must be one of {ENDINGS}")
        if self.hands < 1 or self.max_hands < 1:
            raise ValueError("hands and max_hands must be at least 1")
        if not 9 <= self.win_tricks <= 16:
            raise ValueError("win_tricks must be between 9 and 16 so at most one player can reach it")
        if self.first_dealer not in (0, 1, 2):
            raise ValueError("first_dealer must be 0, 1 or 2")
