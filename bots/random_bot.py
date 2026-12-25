"""The floor of the baseline ladder: uniformly random legal actions."""

from __future__ import annotations

import random
from typing import Any

from engine.core.actions import Action, ActionSpace


class RandomBot:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def choose(self, view: dict[str, Any], space: ActionSpace) -> Action:
        return space.sample(self.rng)
