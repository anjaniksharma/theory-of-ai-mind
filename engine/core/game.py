"""The interface every game plugin implements. The server, runner, CLI and analysis depend only on this."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from engine.core.actions import Action, ActionSpace
from engine.core.events import Draft, Event


@dataclass(frozen=True)
class Status:
    phase: str
    to_act: tuple[int, ...] = ()
    over: bool = False


class Game(Protocol):
    """Event-sourced game rules.

    Commands become events (`decide`, `auto`), and events are the only thing that changes state (`evolve`). Seat views
    are folds over the events a seat may see (`project`); the session filters events before calling `project`, so a
    projection cannot read anything outside the seat's information set.
    """

    id: str
    num_seats: int

    def setup(self, config: Mapping[str, Any], seed: int) -> Any:
        """Initial state before any event. Must not emit or reveal anything."""

    def status(self, state: Any) -> Status:
        """Current phase, the seats that must decide, and whether the game is over."""

    def action_space(self, state: Any, seat: int) -> ActionSpace:
        """What `seat` may do now. Only called for seats in `status(state).to_act`."""

    def decide(self, state: Any, seat: int, action: Action) -> list[Draft]:
        """Events for an action the session has already validated against `action_space`."""

    def auto(self, state: Any) -> list[Draft]:
        """Events for automatic steps (deal, forced moves, scoring). Empty when a seat must decide or the game is over."""

    def evolve(self, state: Any, event: Event) -> None:
        """Apply one event to the state in place. Must copy anything it keeps from the payload."""

    def project(self, events: Sequence[Event], seat: int) -> dict[str, Any]:
        """JSON-serialisable view for `seat`, built only from the events given (already filtered to that seat)."""

    def scores(self, state: Any) -> list[float]:
        """Current score per seat."""

    def rules_text(self, config: Mapping[str, Any]) -> str:
        """Canonical rules for this configuration, for prompts and humans."""

    def describe(self, event: Event, viewer: int | None = None, pretty: bool = True) -> str:
        """One human-readable line for an event, phrased for `viewer` (None = omniscient); codes if not `pretty`."""

    def facts(self, view: dict[str, Any]) -> list[str]:
        """Plain facts about the seat's current decision, derived only from its view (who is winning the trick,
        which legal cards would beat it, ...). Used in agent prompts when TURN_FACTS is on."""

    def render(self, view: dict[str, Any], history: str = "full", pretty: bool = False) -> str:
        """A seat view as text, for humans and prompts. history: "full" (everything the view holds) or "recent"
        (the current situation plus the last completed trick). pretty: card glyphs instead of codes."""
