"""Games in memory, with a durable SQLite log. On startup every game is rebuilt by replaying its action log; the
engine is deterministic, so the rebuilt events match the stored ones."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.core import Action, Event, GameSession
from engine.games import get_game

SCHEMA = """
create table if not exists games (
    game_id text primary key, game text not null, config text not null, seed integer not null,
    seats text not null, created real not null
);
create table if not exists actions (
    game_id text not null, idx integer not null, seat integer not null, action text not null,
    primary key (game_id, idx)
);
create table if not exists events (
    game_id text not null, seq integer not null, type text not null, payload text not null,
    visible_to text not null, primary key (game_id, seq)
);
"""


@dataclass
class Seat:
    seat: int
    label: str  # "human", "llm", "bot:random", ... (admin-only; never shown to players)
    token: str


@dataclass
class GameRecord:
    game_id: str
    game_type: str
    config: dict[str, Any]
    seed: int
    seats: list[Seat]
    session: GameSession
    created: float
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    receipts: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict)  # idempotency

    def seat_for(self, token: str) -> int | None:
        for seat in self.seats:
            if secrets.compare_digest(seat.token, token):
                return seat.seat
        return None


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.games: dict[str, GameRecord] = {}
        self._load()

    def create(self, game_type: str, config: dict[str, Any], seat_labels: Sequence[str], seed: int | None) -> GameRecord:
        game = get_game(game_type)
        if len(seat_labels) != game.num_seats:
            raise ValueError(f"{game_type} needs exactly {game.num_seats} seats")
        seed = secrets.randbelow(2**31) if seed is None else seed
        session = GameSession(game, config, seed)  # validates the config
        prefix = "".join(word[0] for word in game_type.split("_"))
        game_id = f"{prefix}_{secrets.token_hex(4)}"
        seats = [Seat(i, label, secrets.token_urlsafe(24)) for i, label in enumerate(seat_labels)]
        record = GameRecord(game_id, game_type, dict(config), seed, seats, session, time.time())
        self.db.execute(
            "insert into games values (?, ?, ?, ?, ?, ?)",
            (game_id, game_type, json.dumps(config), seed, json.dumps([s.__dict__ for s in seats]), record.created),
        )
        self._append_events(game_id, session.events)
        self.db.commit()
        self.games[game_id] = record
        return record

    def record_action(self, record: GameRecord, seat: int, action: Action, events: Sequence[Event]) -> None:
        idx = len(record.session.actions) - 1
        self.db.execute(
            "insert into actions values (?, ?, ?, ?)", (record.game_id, idx, seat, json.dumps(action.to_dict()))
        )
        self._append_events(record.game_id, events)
        self.db.commit()

    def _append_events(self, game_id: str, events: Sequence[Event]) -> None:
        self.db.executemany(
            "insert into events values (?, ?, ?, ?, ?)",
            [
                (game_id, e.seq, e.type, json.dumps(e.payload), json.dumps(e.to_dict()["visible_to"]))
                for e in events
            ],
        )

    def _load(self) -> None:
        rows = self.db.execute("select game_id, game, config, seed, seats, created from games").fetchall()
        for game_id, game_type, config_json, seed, seats_json, created in rows:
            config = json.loads(config_json)
            actions = [
                (seat, Action.from_dict(json.loads(action)))
                for seat, action in self.db.execute(
                    "select seat, action from actions where game_id = ? order by idx", (game_id,)
                )
            ]
            session = GameSession.replay(get_game(game_type), config, seed, actions)
            seats = [Seat(**s) for s in json.loads(seats_json)]
            self.games[game_id] = GameRecord(game_id, game_type, config, seed, seats, session, created)


def load_admin_token(data_dir: Path) -> str:
    """CARDLAB_ADMIN_TOKEN if set, otherwise a token kept in <data>/admin.token (created on first use)."""
    token = os.environ.get("CARDLAB_ADMIN_TOKEN")
    if token:
        return token
    path = data_dir / "admin.token"
    if path.exists():
        return path.read_text().strip()
    data_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path.write_text(token + "\n")
    path.chmod(0o600)
    return token
