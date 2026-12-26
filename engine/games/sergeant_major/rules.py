"""Canonical rules text, generated from the variant config so prompts always match the engine."""

from __future__ import annotations

from engine.games.sergeant_major.config import SergeantMajorConfig


def rules_text(config: SergeantMajorConfig) -> str:
    if config.kitty_order == "discard_first":
        kitty = "The dealer names trumps, then discards four cards face down, then takes the four kitty cards."
    else:
        kitty = "The dealer names trumps, then takes the four kitty cards, then discards four cards face down."
    if config.ace_high:
        aces = "Ranks from highest to lowest: A K Q J 10 9 8 7 6 5 4 3 2 (aces are high)."
    else:
        aces = "Ranks from highest to lowest: K Q J 10 9 8 7 6 5 4 3 2 A (aces are low)."
    if config.end == "fixed_hands":
        ending = f"The game lasts {config.hands} hands; the highest total score wins."
    else:
        ending = (
            f"The game ends as soon as a player takes {config.win_tricks} or more tricks in one hand; that player "
            f"wins. If no one does within {config.max_hands} hands, the highest total score wins."
        )
    return f"""SERGEANT MAJOR (8-5-3) — three players, a 52-card pack, play passes clockwise (to the left).

Deal: 16 cards each; the last four cards form a face-down kitty. {aces}

Targets: the dealer must take 8 tricks, the player to the dealer's left 5, and the player to the dealer's right 3.
The deal passes to the left after every hand, so each player's target cycles 8 -> 3 -> 5.

Card passing (from the second hand on): each player who took more tricks than their target last hand ("up") gives
one unwanted card per overtrick to a player who was short ("down"). For every card received, the receiver must give
back their highest card of that suit; this can be the very card received if they hold nothing higher. With one up
player, it gives each down player as many cards as that player's undertricks. With two up players, the one with the
higher target for the coming hand trades first.

Trumps and kitty: {kitty} No-trump is not allowed. If the dealer was down and gave back a card of some suit, any
higher card of that suit taken from the kitty is shown privately to the player who traded in that suit.

Play: the player to the dealer's left leads to the first trick. You must follow suit if you can; otherwise you may
play any card (trumping is optional). The highest trump wins the trick; if no trump was played, the highest card of
the suit led wins. Cards of any other suit never win. The winner of each trick leads to the next.

Example: trumps are hearts. Seat 1 leads 9S and seat 2 plays KS. You hold no spades and play 2H: your 2H wins,
because any trump beats every card of another suit. Had you played QD instead, KS would win, since diamonds were
neither led nor trumps. Had you held a spade, you would have had to play one.

Scoring: after each hand, each player scores +1 per trick over their target and -1 per trick short. So every trick
you win is worth one point to you, whatever your target.
{ending}

Card codes are rank + suit: AS = ace of spades, 10H = ten of hearts, 9C = nine of clubs.
Suits: S = spades, H = hearts, D = diamonds, C = clubs."""
