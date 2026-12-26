"""The Board API (ARCHITECTURE.md §4.3, §8.4). Every response a seat receives is computed from the events that seat
may see; the admin token sees everything and is never given to players or runners."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine.core import Action, IllegalAction
from server.store import GameRecord, Store, load_admin_token

KEEPALIVE_SECONDS = 15.0
UI_DIR = Path(__file__).resolve().parent.parent / "ui"


class CreateGame(BaseModel):
    game: str = "sergeant_major"
    config: dict[str, Any] = Field(default_factory=dict)
    seats: list[str] = Field(default_factory=lambda: ["human", "llm", "llm"])
    seed: int | None = None


class ActionRequest(BaseModel):
    action: dict[str, Any]
    idempotency_key: str | None = None


@dataclass(frozen=True)
class Caller:
    admin: bool
    seat: int | None


def create_app(data_dir: str | Path | None = None, admin_token: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("CARDLAB_DATA", "data"))
    store = Store(data / "events.sqlite")
    admin = admin_token or load_admin_token(data)
    app = FastAPI(title="Theory of AI Mind — Board API")
    app.state.store = store

    def bearer(authorization: str | None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token")
        return authorization.removeprefix("Bearer ").strip()

    def require_admin(authorization: str | None) -> None:
        if bearer(authorization) != admin:
            raise HTTPException(403, "admin token required")

    def lookup(game_id: str, authorization: str | None) -> tuple[GameRecord, Caller]:
        record = store.games.get(game_id)
        if record is None:
            raise HTTPException(404, f"no game {game_id!r}")
        token = bearer(authorization)
        if token == admin:
            return record, Caller(admin=True, seat=None)
        seat = record.seat_for(token)
        if seat is None:
            raise HTTPException(403, "this token does not belong to a seat in this game")
        return record, Caller(admin=False, seat=seat)

    def require_seat(caller: Caller) -> int:
        if caller.seat is None:
            raise HTTPException(400, "this endpoint needs a seat token")
        return caller.seat

    def status_for(record: GameRecord, caller: Caller) -> dict[str, Any]:
        status = record.session.status
        return {
            "phase": status.phase,
            "to_act": list(status.to_act),
            "game_over": status.over,
            "is_my_turn": caller.seat is not None and caller.seat in status.to_act,
        }

    def log_after(record: GameRecord, caller: Caller, after_seq: int) -> list[dict[str, Any]]:
        game = record.session.game
        items = []
        for event in record.session.events[after_seq + 1 :]:
            if caller.admin or event.visible(caller.seat):
                items.append({**event.to_dict(), "text": game.describe(event, caller.seat)})
        return items

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "games": len(store.games)}

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/play/")

    @app.post("/games")
    async def create_game(body: CreateGame, authorization: str | None = Header(None)) -> dict[str, Any]:
        require_admin(authorization)
        try:
            record = store.create(body.game, body.config, body.seats, body.seed)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {
            "game_id": record.game_id,
            "game": record.game_type,
            "config": record.config,
            "seed": record.seed,
            "seats": [{"seat": s.seat, "label": s.label, "token": s.token} for s in record.seats],
        }

    @app.get("/games")
    async def list_games(authorization: str | None = Header(None)) -> list[dict[str, Any]]:
        require_admin(authorization)
        return [
            {
                "game_id": r.game_id,
                "game": r.game_type,
                "seats": [s.label for s in r.seats],
                "phase": r.session.status.phase,
                "game_over": r.session.status.over,
                "scores": r.session.game.scores(r.session.state),
                "created": r.created,
            }
            for r in sorted(store.games.values(), key=lambda r: r.created)
        ]

    @app.get("/games/{game_id}/view")
    async def view(game_id: str, seat: int | None = None, authorization: str | None = Header(None)) -> dict[str, Any]:
        record, caller = lookup(game_id, authorization)
        if caller.admin:
            if seat is None:
                raise HTTPException(400, "admin must say which seat's view to show (?seat=N)")
            return record.session.view(seat)
        return record.session.view(caller.seat)

    @app.get("/games/{game_id}/rules")
    async def rules(game_id: str, authorization: str | None = Header(None)) -> dict[str, str]:
        record, _ = lookup(game_id, authorization)
        return {"text": record.session.game.rules_text(record.config)}

    @app.get("/games/{game_id}/wait")
    async def wait(game_id: str, timeout: float = 30.0, authorization: str | None = Header(None)) -> dict[str, Any]:
        record, caller = lookup(game_id, authorization)
        seat = require_seat(caller)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(max(timeout, 0.0), 300.0)
        async with record.changed:
            while True:
                status = record.session.status
                remaining = deadline - loop.time()
                if status.over or seat in status.to_act or remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(record.changed.wait(), remaining)
                except TimeoutError:
                    break
            return status_for(record, caller)

    @app.post("/games/{game_id}/actions")
    async def act(game_id: str, body: ActionRequest, authorization: str | None = Header(None)) -> dict[str, Any]:
        record, caller = lookup(game_id, authorization)
        seat = require_seat(caller)
        async with record.changed:
            key = (seat, body.idempotency_key) if body.idempotency_key else None
            if key and key in record.receipts:
                return record.receipts[key]
            try:
                action = Action.from_dict(body.action)
                events = record.session.act(seat, action)
            except IllegalAction as exc:
                raise HTTPException(400, str(exc)) from None
            store.record_action(record, seat, action, events)
            game = record.session.game
            visible = [e for e in events if e.visible(seat)]
            response = {
                "events": [{**e.to_dict(), "text": game.describe(e, seat)} for e in visible],
                **status_for(record, caller),
            }
            if key:
                record.receipts[key] = response
            record.changed.notify_all()
            return response

    @app.get("/games/{game_id}/log")
    async def log(game_id: str, after_seq: int = -1, authorization: str | None = Header(None)) -> list[dict[str, Any]]:
        record, caller = lookup(game_id, authorization)
        return log_after(record, caller, after_seq)

    @app.get("/games/{game_id}/events")
    async def events(game_id: str, authorization: str | None = Header(None)) -> list[dict[str, Any]]:
        require_admin(authorization)
        record, caller = lookup(game_id, authorization)
        return log_after(record, caller, -1)

    @app.get("/games/{game_id}/stream")
    async def stream(game_id: str, request: Request, after_seq: int = -1,
                     authorization: str | None = Header(None)) -> StreamingResponse:
        """Server-sent events: everything the caller may see after `after_seq`, then live updates."""
        record, caller = lookup(game_id, authorization)

        async def frames():
            cursor = after_seq
            while not await request.is_disconnected():
                async with record.changed:
                    if len(record.session.events) - 1 <= cursor and not record.session.status.over:
                        try:
                            await asyncio.wait_for(record.changed.wait(), KEEPALIVE_SECONDS)
                        except TimeoutError:
                            pass
                    batch = log_after(record, caller, cursor)
                    cursor = len(record.session.events) - 1
                    status = status_for(record, caller)
                for item in batch:
                    yield f"id: {item['seq']}\nevent: game_event\ndata: {json.dumps({**item, 'status': status})}\n\n"
                if status["game_over"]:
                    yield f"event: end\ndata: {json.dumps(status)}\n\n"
                    return
                if not batch:
                    yield ": keepalive\n\n"

        return StreamingResponse(frames(), media_type="text/event-stream")

    if UI_DIR.is_dir():
        app.mount("/play", StaticFiles(directory=UI_DIR, html=True), name="play")  # the Play screen (§8.2)
    return app
