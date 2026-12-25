"""Async client for the Board API, shared by cardcli, agent runners and bots so they all see the same thing."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from engine.core import Action

DEFAULT_URL = "http://127.0.0.1:8765"


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class IllegalMove(ApiError):
    """The server rejected a move; `detail` says why in words a player or model can act on."""


class _Http:
    def __init__(self, base_url: str, token: str, transport: httpx.AsyncBaseTransport | None, timeout: float):
        self._http = httpx.AsyncClient(
            base_url=base_url, headers={"Authorization": f"Bearer {token}"}, transport=transport, timeout=timeout
        )

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            error = IllegalMove if response.status_code == 400 else ApiError
            raise error(response.status_code, str(detail))
        return response.json()

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


class GameClient(_Http):
    """One seat's connection to one game (or the admin's, for spectating)."""

    def __init__(self, base_url: str, token: str, game_id: str, *,
                 transport: httpx.AsyncBaseTransport | None = None, timeout: float = 60.0):
        super().__init__(base_url, token, transport, timeout)
        self.game_id = game_id

    async def view(self, seat: int | None = None) -> dict[str, Any]:
        params = {"seat": seat} if seat is not None else None
        return await self._request("GET", f"/games/{self.game_id}/view", params=params)

    async def rules(self) -> str:
        return (await self._request("GET", f"/games/{self.game_id}/rules"))["text"]

    async def wait(self, timeout: float = 30.0) -> dict[str, Any]:
        """Block until it is this seat's turn, the game ends, or `timeout` seconds pass."""
        return await self._request("GET", f"/games/{self.game_id}/wait", params={"timeout": timeout},
                                   timeout=timeout + 15.0)

    async def act(self, action: Action | dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
        payload = action.to_dict() if isinstance(action, Action) else action
        body = {"action": payload, "idempotency_key": idempotency_key}
        return await self._request("POST", f"/games/{self.game_id}/actions", json=body)

    async def log(self, after_seq: int = -1) -> list[dict[str, Any]]:
        return await self._request("GET", f"/games/{self.game_id}/log", params={"after_seq": after_seq})

    async def events(self) -> list[dict[str, Any]]:
        return await self._request("GET", f"/games/{self.game_id}/events")

    async def stream(self, after_seq: int = -1) -> AsyncIterator[dict[str, Any]]:
        """Yield each event as the server pushes it; ends after the game is over."""
        params = {"after_seq": after_seq}
        async with self._http.stream("GET", f"/games/{self.game_id}/stream", params=params, timeout=None) as response:
            if response.status_code >= 400:
                await response.aread()
                raise ApiError(response.status_code, response.text)
            kind, data = None, []
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    kind = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data.append(line.removeprefix("data:").strip())
                elif line == "" and data:
                    payload = json.loads("\n".join(data))
                    if kind == "end":
                        return
                    yield payload
                    kind, data = None, []


class AdminClient(_Http):
    def __init__(self, base_url: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 60.0):
        super().__init__(base_url, token, transport, timeout)
        self.base_url, self.token, self.transport = base_url, token, transport

    async def create_game(self, game: str = "sergeant_major", config: dict[str, Any] | None = None,
                          seats: Sequence[str] = ("human", "llm", "llm"), seed: int | None = None) -> dict[str, Any]:
        body = {"game": game, "config": config or {}, "seats": list(seats), "seed": seed}
        return await self._request("POST", "/games", json=body)

    async def list_games(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/games")

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health")

    def game(self, game_id: str) -> GameClient:
        return GameClient(self.base_url, self.token, game_id, transport=self.transport)
