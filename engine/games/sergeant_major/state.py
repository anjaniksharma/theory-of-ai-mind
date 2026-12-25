"""Full (omniscient) game state. Only the engine sees this; seats see projections of the event log."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from engine.games.sergeant_major.config import SergeantMajorConfig


def _zeros() -> list[int]:
    return [0, 0, 0]


def _empty_hands() -> list[list[str]]:
    return [[], [], []]


@dataclass
class SergeantMajorState:
    config: SergeantMajorConfig
    seed: int
    phase: str = "pre_deal"
    dealer: int = 0
    scores: list[int] = field(default_factory=_zeros)
    last_diffs: list[int] | None = None  # over/undertricks of the previous hand; drives card passing
    hands_played: int = 0
    winners: list[int] | None = None

    # Reset at the start of every hand.
    hand_no: int = 0
    targets: list[int] = field(default_factory=_zeros)
    hands: list[list[str]] = field(default_factory=_empty_hands)
    kitty: list[str] = field(default_factory=list)
    discards: list[str] = field(default_factory=list)
    trump: str | None = None
    pass_plan: list[dict[str, Any]] = field(default_factory=list)
    pass_round: int = 0
    received: dict[int, list[str]] = field(default_factory=dict)  # this round: receiver -> cards received
    returned: list[int] = field(default_factory=list)  # this round: receivers that have returned cards
    trades: list[dict[str, Any]] = field(default_factory=list)  # this hand: completed give/return pairs
    leader: int = 0
    current_trick: list[list[Any]] = field(default_factory=list)  # [[seat, card], ...]
    trick_no: int = 0  # completed tricks this hand
    tricks_won: list[int] = field(default_factory=_zeros)
    played: list[str] = field(default_factory=list)

    def start_hand(self, hand_no: int, dealer: int, targets: list[int], pass_plan: list[dict[str, Any]]) -> None:
        self.hand_no = hand_no
        self.dealer = dealer
        self.targets = list(targets)
        self.hands = _empty_hands()
        self.kitty = []
        self.discards = []
        self.trump = None
        self.pass_plan = [{"giver": r["giver"], "gives": [list(g) for g in r["gives"]]} for r in pass_plan]
        self.pass_round = 0
        self.received = {}
        self.returned = []
        self.trades = []
        self.leader = (dealer + 1) % 3
        self.current_trick = []
        self.trick_no = 0
        self.tricks_won = _zeros()
        self.played = []
