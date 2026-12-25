"""A running game: validates actions, records events, advances automatic steps and builds seat views."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from engine.core.actions import Action, ActionSpace
from engine.core.events import Draft, Event
from engine.core.game import Game, Status


class IllegalAction(Exception):
    """Raised with a message precise enough for a player or a model to correct its move."""


class GameSession:
    MAX_AUTO_STEPS = 10_000

    def __init__(self, game: Game, config: Mapping[str, Any] | None = None, seed: int = 0, *, state: Any = None):
        self.game = game
        self.config = dict(config or {})
        self.seed = seed
        self.state = state if state is not None else game.setup(self.config, seed)
        self.events: list[Event] = []
        self.actions: list[tuple[int, Action]] = []
        self._advance()

    @property
    def status(self) -> Status:
        return self.game.status(self.state)

    def action_space(self, seat: int) -> ActionSpace | None:
        status = self.status
        if status.over or seat not in status.to_act:
            return None
        return self.game.action_space(self.state, seat)

    def act(self, seat: int, action: Action) -> list[Event]:
        status = self.status
        if status.over:
            raise IllegalAction("the game is over")
        if seat not in status.to_act:
            waiting = ", ".join(f"seat {s}" for s in status.to_act) or "no one"
            raise IllegalAction(f"not your turn: waiting for {waiting} ({status.phase})")
        error = self.game.action_space(self.state, seat).validate(action)
        if error:
            raise IllegalAction(error)
        start = len(self.events)
        self._record(self.game.decide(self.state, seat, action))
        self.actions.append((seat, action))
        self._advance()
        return self.events[start:]

    def visible_events(self, seat: int) -> list[Event]:
        return [e for e in self.events if e.visible(seat)]

    def view(self, seat: int) -> dict[str, Any]:
        status = self.status
        visible = self.visible_events(seat)
        view = self.game.project(visible, seat)
        space = self.action_space(seat)
        view.update(
            seq=visible[-1].seq if visible else -1,
            phase=status.phase,
            to_act=list(status.to_act),
            game_over=status.over,
            action_space=space.to_dict() if space else None,
        )
        return view

    @classmethod
    def replay(
        cls, game: Game, config: Mapping[str, Any] | None, seed: int, actions: Iterable[tuple[int, Action]]
    ) -> GameSession:
        """Re-run a game from its seed and action log; determinism means the events come out identical."""
        session = cls(game, config, seed)
        for seat, action in actions:
            session.act(seat, action)
        return session

    @staticmethod
    def fold(game: Game, config: Mapping[str, Any] | None, seed: int, events: Iterable[Event]) -> Any:
        """Rebuild state from an event log alone."""
        state = game.setup(dict(config or {}), seed)
        for event in events:
            game.evolve(state, event)
        return state

    def _record(self, drafts: Iterable[Draft]) -> None:
        for draft in drafts:
            event = Event(len(self.events), draft.type, copy.deepcopy(draft.payload), draft.visible_to)
            self.events.append(event)
            self.game.evolve(self.state, event)

    def _advance(self) -> None:
        for _ in range(self.MAX_AUTO_STEPS):
            drafts = self.game.auto(self.state)
            if not drafts:
                return
            self._record(drafts)
        raise RuntimeError("automatic steps did not settle")
