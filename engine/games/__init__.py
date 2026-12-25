"""Registry of game plugins. Adding a game: implement `engine.core.Game` and register it here."""

from engine.core.game import Game
from engine.games.sergeant_major import SergeantMajor

GAMES: dict[str, type] = {SergeantMajor.id: SergeantMajor}


def get_game(game_id: str) -> Game:
    try:
        return GAMES[game_id]()
    except KeyError:
        raise ValueError(f"unknown game {game_id!r}; available: {sorted(GAMES)}") from None
