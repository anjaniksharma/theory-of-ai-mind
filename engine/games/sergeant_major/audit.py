"""Independent checks used by tests and self-play: no seat view may contain a card the seat cannot know, and every
card is always accounted for.

Knowledge is derived from what each event *means* (who dealt, gave, received, discarded, saw), never from the
engine's `visible_to` labels, so a mislabelled event or a sloppy projection shows up as a leak.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from engine.core.cards import make_deck
from engine.core.events import Event
from engine.core.session import GameSession

CARD_CODE = re.compile(r"\b[2-9TJQKA][SHDC]\b")


def cards_mentioned(obj: Any) -> set[str]:
    return set(CARD_CODE.findall(json.dumps(obj)))


def knowledge(events: Sequence[Event], seat: int) -> dict[int, set[str]]:
    """Per hand number: the cards `seat` is entitled to have seen."""
    known: dict[int, set[str]] = defaultdict(set)
    hand_no = 0
    for event in events:
        p, kind = event.payload, event.type
        if kind == "hand_started":
            hand_no = p["hand_no"]
        elif kind == "dealt" and p["seat"] == seat:
            known[hand_no].update(p["cards"])
        elif kind in ("cards_given", "cards_returned") and seat in (p["from"], p["to"]):
            known[hand_no].update(p["cards"])
        elif kind in ("discarded", "kitty_taken") and p["seat"] == seat:
            known[hand_no].update(p["cards"])
        elif kind == "kitty_revealed" and seat in (p["seat"], p["to"]):
            known[hand_no].update(p["cards"])
        elif kind == "card_played":
            known[hand_no].add(p["card"])
    return known


def check_no_leaks(session: GameSession) -> None:
    for seat in range(3):
        view = session.view(seat)
        known = knowledge(session.events, seat)
        assert set(view["my_hand"]) == set(session.state.hands[seat]), f"seat {seat}: my_hand differs from truth"
        current = {key: value for key, value in view.items() if key != "past_hands"}
        leaked = cards_mentioned(current) - known[view["hand_no"]]
        assert not leaked, f"seat {seat} can see {sorted(leaked)} in hand {view['hand_no']}"
        for past in view["past_hands"]:
            leaked = cards_mentioned(past) - known[past["hand_no"]]
            assert not leaked, f"seat {seat} can see {sorted(leaked)} in past hand {past['hand_no']}"


def check_conservation(session: GameSession) -> None:
    state = session.state
    if state.hand_no == 0:
        return
    cards = [c for hand in state.hands for c in hand] + state.kitty + state.discards + state.played
    assert len(cards) == 52 and set(cards) == set(make_deck()), "cards were lost or duplicated"
    assert sum(state.scores) == 0, "Sergeant Major is zero-sum: scores must total 0"
