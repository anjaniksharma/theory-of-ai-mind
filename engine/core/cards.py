"""Card codes are two-character strings, rank then suit: "AS", "TH", "9C".

Codes (never pretty glyphs) are used in events, views and prompts, so they can be validated and scanned reliably.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

SUITS = ("S", "H", "D", "C")
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUIT_NAMES = {"S": "spades", "H": "hearts", "D": "diamonds", "C": "clubs"}
SUIT_SYMBOLS = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}


def make_deck() -> list[str]:
    return [rank + suit for suit in SUITS for rank in RANKS]


def suit_of(card: str) -> str:
    return card[1]


def rank_value(card: str, ace_high: bool = True) -> int:
    """2..14 with ace high; ace counts 1 when ace_high is False."""
    if card[0] == "A" and not ace_high:
        return 1
    return RANKS.index(card[0]) + 2


def parse_card(text: str) -> str:
    """Normalise user input such as "10h", "qs" or "AD" to a card code."""
    code = text.strip().upper().replace("10", "T")
    if len(code) != 2 or code[0] not in RANKS or code[1] not in SUITS:
        raise ValueError(f"not a card: {text!r} (use rank + suit, e.g. AS, TH, 9C)")
    return code


def parse_suit(text: str) -> str:
    """Accept "H", "hearts" or "♥"."""
    cleaned = text.strip()
    for suit in SUITS:
        if cleaned.upper() == suit or cleaned.lower() == SUIT_NAMES[suit] or cleaned == SUIT_SYMBOLS[suit]:
            return suit
    raise ValueError(f"not a suit: {text!r} (use S, H, D or C)")


def sort_cards(cards: Iterable[str], ace_high: bool = True) -> list[str]:
    """Group by suit (S, H, D, C), highest rank first within a suit."""
    return sorted(cards, key=lambda c: (SUITS.index(suit_of(c)), -rank_value(c, ace_high)))


def display_code(card: str) -> str:
    """The code shown to models: tens as "10C" rather than "TC", which small models misread as a nine.
    `parse_card` maps it back."""
    return "10" + card[1] if len(card) == 2 and card[0] == "T" and card[1] in SUITS else card


def pretty(card: str) -> str:
    rank = "10" if card[0] == "T" else card[0]
    return rank + SUIT_SYMBOLS[suit_of(card)]


def shuffled_deck(seed_material: str) -> list[str]:
    """Deterministic shuffle; string seeds hash the same across processes and Python runs."""
    deck = make_deck()
    random.Random(seed_material).shuffle(deck)
    return deck
