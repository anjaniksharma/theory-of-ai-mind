"""Bot-only games for smoke checks (ARCHITECTURE.md §10, step S1).

    uv run python -m bots.selfplay --games 1000 --audit
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from bots.random_bot import RandomBot
from engine.core.game import Game
from engine.core.session import GameSession


def play_game(
    game: Game,
    config: Mapping[str, Any] | None,
    seed: int,
    bots: Sequence[Any],
    on_step: Callable[[GameSession], None] | None = None,
) -> GameSession:
    session = GameSession(game, config, seed)
    if on_step:
        on_step(session)
    while not session.status.over:
        seat = session.status.to_act[0]
        action = bots[seat].choose(session.view(seat), session.action_space(seat))
        session.act(seat, action)
        if on_step:
            on_step(session)
    return session


def main() -> None:
    from engine.games.sergeant_major import SergeantMajor
    from engine.games.sergeant_major.audit import check_conservation, check_no_leaks

    parser = argparse.ArgumentParser(description="Run random-bot Sergeant Major games.")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hands", type=int, default=3)
    parser.add_argument("--kitty-order", choices=["discard_first", "pickup_first"], default="discard_first")
    parser.add_argument("--audit", action="store_true", help="check for leaks and lost cards after every action")
    args = parser.parse_args()

    def audit(session: GameSession) -> None:
        check_no_leaks(session)
        check_conservation(session)

    config = {"hands": args.hands, "kitty_order": args.kitty_order}
    started = time.perf_counter()
    events, finals = [], []
    for i in range(args.games):
        seed = args.seed + i
        bots = [RandomBot(seed * 3 + s) for s in range(3)]
        session = play_game(SergeantMajor(), config, seed, bots, on_step=audit if args.audit else None)
        events.append(len(session.events))
        finals.append(session.state.scores)
    elapsed = time.perf_counter() - started

    print(f"games: {args.games} in {elapsed:.1f}s ({elapsed / args.games * 1000:.0f} ms/game)")
    print(f"events per game: mean {statistics.mean(events):.0f}")
    for seat in range(3):
        print(f"seat {seat} mean final score: {statistics.mean(f[seat] for f in finals):+.2f}")
    if args.audit:
        print("audit: no leaks, all cards accounted for, scores zero-sum")


if __name__ == "__main__":
    main()
