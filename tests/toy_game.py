"""A deliberately tiny second game, used only in tests, so the engine core cannot quietly bend to Sergeant Major.

Each round: deal three of ten spades to each seat (one card stays hidden), every seat passes one card to its left,
then every seat plays one card; the highest card scores a point.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.core import NOBODY, Action, ChooseOne, Draft, Event, Status, only
from engine.core.cards import rank_value

DECK = [rank + "S" for rank in "23456789TJ"]


@dataclass
class ToyState:
    seed: int
    rounds: int
    phase: str = "pre_deal"
    round_no: int = 0
    hands: list[list[str]] = field(default_factory=lambda: [[], [], []])
    turn: int = 0
    trick: list[list[Any]] = field(default_factory=list)
    points: list[int] = field(default_factory=lambda: [0, 0, 0])


class PassAndPlay:
    id = "pass_and_play"
    num_seats = 3

    def setup(self, config: Mapping[str, Any], seed: int) -> ToyState:
        return ToyState(seed=seed, rounds=int(config.get("rounds", 2)))

    def status(self, state: ToyState) -> Status:
        if state.phase == "over":
            return Status("over", (), over=True)
        if state.phase in ("pass", "play"):
            return Status(state.phase, (state.turn,))
        return Status(state.phase)

    def action_space(self, state: ToyState, seat: int) -> ChooseOne:
        return ChooseOne(state.phase, tuple(state.hands[seat]))

    def decide(self, state: ToyState, seat: int, action: Action) -> list[Draft]:
        if state.phase == "pass":
            to = (seat + 1) % 3
            return [Draft("passed", {"from": seat, "to": to, "card": action.value}, only(seat, to))]
        return [Draft("played", {"seat": seat, "card": action.value})]

    def auto(self, state: ToyState) -> list[Draft]:
        if state.phase == "pre_deal":
            deck = DECK.copy()
            random.Random(f"toy:{state.seed}:{state.round_no + 1}").shuffle(deck)
            return [
                Draft("round_started", {"round": state.round_no + 1}),
                *(Draft("dealt", {"seat": s, "cards": sorted(deck[3 * s : 3 * s + 3])}, only(s)) for s in range(3)),
                Draft("hidden", {"card": deck[9]}, NOBODY),
            ]
        if state.phase == "scoring":
            seat, card = max(state.trick, key=lambda play: rank_value(play[1]))
            return [Draft("round_won", {"seat": seat, "card": card})]
        if state.phase == "final":
            return [Draft("game_over", {"points": list(state.points)})]
        return []

    def evolve(self, state: ToyState, event: Event) -> None:
        p = event.payload
        if event.type == "round_started":
            state.round_no, state.trick, state.turn, state.phase = p["round"], [], 0, "dealing"
        elif event.type == "dealt":
            state.hands[p["seat"]] = list(p["cards"])
        elif event.type == "hidden":
            state.phase = "pass"
        elif event.type == "passed":
            state.hands[p["from"]].remove(p["card"])
            state.hands[p["to"]] = sorted(state.hands[p["to"]] + [p["card"]])
            state.turn += 1
            if state.turn == 3:
                state.turn, state.phase = 0, "play"
        elif event.type == "played":
            state.hands[p["seat"]].remove(p["card"])
            state.trick.append([p["seat"], p["card"]])
            state.turn += 1
            if state.turn == 3:
                state.phase = "scoring"
        elif event.type == "round_won":
            state.points[p["seat"]] += 1
            state.phase = "pre_deal" if state.round_no < state.rounds else "final"
        elif event.type == "game_over":
            state.phase = "over"

    def project(self, events: Sequence[Event], seat: int) -> dict[str, Any]:
        view: dict[str, Any] = {"game": self.id, "seat": seat, "round": 0, "my_hand": [], "passes": [], "trick": [],
                                "points": [0, 0, 0]}
        for event in events:
            p = event.payload
            if event.type == "round_started":
                view.update(round=p["round"], my_hand=[], passes=[], trick=[])
            elif event.type == "dealt":
                view["my_hand"] = list(p["cards"])
            elif event.type == "passed":
                if p["from"] == seat:
                    view["my_hand"].remove(p["card"])
                if p["to"] == seat:
                    view["my_hand"] = sorted(view["my_hand"] + [p["card"]])
                view["passes"].append(dict(p))
            elif event.type == "played":
                if p["seat"] == seat:
                    view["my_hand"].remove(p["card"])
                view["trick"].append(dict(p))
            elif event.type == "round_won":
                view["points"][p["seat"]] += 1
        return view

    def scores(self, state: ToyState) -> list[float]:
        return list(state.points)

    def rules_text(self, config: Mapping[str, Any]) -> str:
        return "Pass one card left, then play one card; the highest card scores."

    def describe(self, event: Event, viewer: int | None = None, pretty: bool = True) -> str:
        return event.type

    def facts(self, view: dict[str, Any]) -> list[str]:
        return []

    def render(self, view: dict[str, Any], history: str = "full", pretty: bool = False) -> str:
        return f"Round {view['round']}. Your cards: {' '.join(view['my_hand'])}. Points: {view['points']}."
