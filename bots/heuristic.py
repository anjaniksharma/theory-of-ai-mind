"""Second rung of the baseline ladder: a simple, sensible Sergeant Major strategy that uses only the seat's view.

Also the agent runner's fallback when a model fails to produce a legal move.
"""

from __future__ import annotations

import random
from typing import Any

from engine.core.actions import Action, ActionSpace
from engine.core.cards import SUITS, rank_value, suit_of

HONOURS = {"A": 4, "K": 3, "Q": 2, "J": 1}


class HeuristicBot:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)  # only for games this bot does not know

    def choose(self, view: dict[str, Any], space: ActionSpace) -> Action:
        if view.get("game") != "sergeant_major":
            return space.sample(self.rng)
        ace_high = (view.get("config") or {}).get("ace", "high") == "high"

        def rank(card: str) -> int:
            return rank_value(card, ace_high)

        hand = list(view["my_hand"])
        if space.kind == "trump":
            return Action("trump", self._best_trump(hand))
        if space.kind in ("give", "discard"):
            return Action(space.kind, tuple(self._shed(hand, space.k, view.get("trump"), rank)))
        if space.kind == "play":
            return Action("play", self._play(view, list(space.options), rank))
        return space.sample(self.rng)

    @staticmethod
    def _best_trump(hand: list[str]) -> str:
        def strength(suit: str) -> int:
            cards = [c for c in hand if suit_of(c) == suit]
            return 2 * len(cards) + sum(HONOURS.get(c[0], 0) for c in cards)

        return max(SUITS, key=strength)

    @staticmethod
    def _shed(hand: list[str], k: int, trump: str | None, rank) -> list[str]:
        """Low cards from short non-trump suits first: cheap to lose, and shortening a suit makes a void."""
        length = {suit: sum(1 for c in hand if suit_of(c) == suit) for suit in SUITS}
        return sorted(hand, key=lambda c: (suit_of(c) == trump, length[suit_of(c)], rank(c)))[:k]

    @staticmethod
    def _play(view: dict[str, Any], legal: list[str], rank) -> str:
        trump = view["trump"]
        trick = [p["card"] for p in view["current_trick"]]
        if not trick:
            top = 14 if rank("AS") == 14 else 13
            sure = [c for c in legal if suit_of(c) != trump and rank(c) == top]
            if sure:
                return sure[0]
            plain = [c for c in legal if suit_of(c) != trump]
            if not plain:
                return max(legal, key=rank)
            length = {suit: sum(1 for c in plain if suit_of(c) == suit) for suit in SUITS}
            return min(plain, key=lambda c: (-length[suit_of(c)], rank(c)))

        led = suit_of(trick[0])
        trumps = [c for c in trick if suit_of(c) == trump]
        best = max(trumps, key=rank) if trumps else max((c for c in trick if suit_of(c) == led), key=rank)

        def beats(card: str) -> bool:
            if suit_of(card) == suit_of(best):
                return rank(card) > rank(best)
            return suit_of(card) == trump

        winners = [c for c in legal if beats(c)]
        if winners:
            return min(winners, key=lambda c: (suit_of(c) == trump, rank(c)))  # win as cheaply as possible
        return min(legal, key=lambda c: (suit_of(c) == trump, rank(c)))  # otherwise throw the least useful card
