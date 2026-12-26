"""Sergeant Major (8-5-3) for three players. Rules: https://www.pagat.com/quotawhist/sergeant.html

Seats are 0, 1, 2 clockwise. Play passes to the left, so a seat's left neighbour is (seat + 1) % 3.
House rules where the sources are silent: discards stay face down until post-game analysis, and a player who
receives several cards of one suit returns that many of their highest cards in it (equivalent to returning one at a
time in any order).
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from engine.core.actions import Action, ActionSpace, ChooseK, ChooseOne
from engine.core.cards import SUIT_NAMES, SUIT_SYMBOLS, SUITS, display_code, rank_value, shuffled_deck, sort_cards, suit_of
from engine.core.cards import pretty as pretty_card  # `render` has a parameter named `pretty`
from engine.core.events import NOBODY, Draft, Event, only
from engine.core.game import Status
from engine.games.sergeant_major.config import SergeantMajorConfig
from engine.games.sergeant_major.rules import rules_text
from engine.games.sergeant_major.state import SergeantMajorState

SEATS = (0, 1, 2)
HAND_SIZE = 16
KITTY_SIZE = 4
TRICKS_PER_HAND = 16

DealFn = Callable[[int, int, int], tuple[list[list[str]], list[str]]]


def left_of(seat: int) -> int:
    return (seat + 1) % 3


def right_of(seat: int) -> int:
    return (seat + 2) % 3


def targets_for(dealer: int) -> list[int]:
    targets = [0, 0, 0]
    targets[dealer], targets[left_of(dealer)], targets[right_of(dealer)] = 8, 5, 3
    return targets


def standard_deal(seed: int, hand_no: int, dealer: int) -> tuple[list[list[str]], list[str]]:
    """Shuffle deterministically and deal singly from the dealer's left; the last four cards form the kitty."""
    deck = shuffled_deck(f"sergeant_major:{seed}:{hand_no}")
    hands: list[list[str]] = [[], [], []]
    for i, card in enumerate(deck[: HAND_SIZE * 3]):
        hands[(dealer + 1 + i) % 3].append(card)
    return hands, deck[HAND_SIZE * 3 :]


def pass_plan(last_diffs: Sequence[int], targets: Sequence[int]) -> list[dict[str, Any]]:
    """Card-passing rounds for the coming hand, from last hand's over/undertricks.

    Every up player gets one round, highest coming-hand target first. With one up player it gives each down player
    as many cards as that player's undertricks; with two up players each gives the single down player one card per
    overtrick. Targets always total 16, so overtricks and undertricks balance.
    """
    ups = sorted((s for s in SEATS if last_diffs[s] > 0), key=lambda s: -targets[s])
    downs = [s for s in SEATS if last_diffs[s] < 0]
    rounds = []
    for giver in ups:
        receivers = sorted(downs, key=lambda r: (r - giver) % 3)  # clockwise from the giver
        gives = [[r, -last_diffs[r] if len(ups) == 1 else last_diffs[giver]] for r in receivers]
        rounds.append({"giver": giver, "gives": gives})
    return rounds


class SergeantMajor:
    id = "sergeant_major"
    num_seats = 3

    def __init__(self, deal_fn: DealFn | None = None):
        self._deal = deal_fn or standard_deal

    # ---- setup and status ----------------------------------------------------------------------------------------

    def setup(self, config: Mapping[str, Any], seed: int) -> SergeantMajorState:
        cfg = SergeantMajorConfig.from_dict(config)
        return SergeantMajorState(config=cfg, seed=seed, dealer=cfg.first_dealer)

    def status(self, state: SergeantMajorState) -> Status:
        phase = state.phase
        if phase == "game_over":
            return Status(phase, (), over=True)
        if phase == "passing":
            return Status(phase, (state.pass_plan[state.pass_round]["giver"],))
        if phase in ("trump", "discard"):
            return Status(phase, (state.dealer,))
        if phase == "play":
            return Status(phase, ((state.leader + len(state.current_trick)) % 3,))
        return Status(phase)

    def scores(self, state: SergeantMajorState) -> list[float]:
        return list(state.scores)

    def rules_text(self, config: Mapping[str, Any]) -> str:
        return rules_text(SergeantMajorConfig.from_dict(config))

    # ---- decisions -----------------------------------------------------------------------------------------------

    def action_space(self, state: SergeantMajorState, seat: int) -> ActionSpace:
        hand = tuple(state.hands[seat])
        if state.phase == "passing":
            receiver, k = self._pending_give(state)
            note = f"give {k} unwanted card(s) to seat {receiver}; they return their highest card of each suit you give"
            return ChooseK("give", hand, k, note=note, context={"to": receiver})
        if state.phase == "trump":
            return ChooseOne("trump", SUITS, note="name the trump suit; no-trump is not allowed")
        if state.phase == "discard":
            return ChooseK("discard", hand, KITTY_SIZE, note="discard four cards face down")
        if state.phase == "play":
            return self._play_space(state, hand)
        raise ValueError(f"no decision in phase {state.phase!r}")

    def decide(self, state: SergeantMajorState, seat: int, action: Action) -> list[Draft]:
        ace_high = state.config.ace_high
        if state.phase == "passing":
            receiver, _ = self._pending_give(state)
            cards = sort_cards(action.value, ace_high)
            return [Draft("cards_given", {"from": seat, "to": receiver, "cards": cards}, only(seat, receiver))]
        if state.phase == "trump":
            return [Draft("trump_named", {"seat": seat, "suit": action.value})]
        if state.phase == "discard":
            cards = sort_cards(action.value, ace_high)
            return [
                Draft("discarded", {"seat": seat, "cards": cards}, only(seat)),
                Draft("dealer_discarded", {"seat": seat, "count": KITTY_SIZE}),
            ]
        if state.phase == "play":
            return [Draft("card_played", {"seat": seat, "card": action.value, "trick": state.trick_no + 1})]
        raise ValueError(f"no decision in phase {state.phase!r}")

    def _pending_give(self, state: SergeantMajorState) -> tuple[int, int]:
        for receiver, k in state.pass_plan[state.pass_round]["gives"]:
            if receiver not in state.received:
                return receiver, k
        raise RuntimeError("no pending give in this passing round")

    def _play_space(self, state: SergeantMajorState, hand: tuple[str, ...]) -> ChooseOne:
        if not state.current_trick:
            return ChooseOne("play", hand, note="you lead: any card")
        led = suit_of(state.current_trick[0][1])
        follow = tuple(c for c in hand if suit_of(c) == led)
        if follow:
            return ChooseOne("play", follow, note=f"must follow suit: {SUIT_NAMES[led]} led")
        return ChooseOne("play", hand, note=f"no {SUIT_NAMES[led]} in hand: any card")

    # ---- automatic steps -----------------------------------------------------------------------------------------

    def auto(self, state: SergeantMajorState) -> list[Draft]:
        phase = state.phase
        if phase == "pre_deal":
            # The seed is never put in an event: anyone who saw it could reconstruct every deal.
            started = Draft("game_started", {"game": self.id, "seats": 3, "config": state.config.to_dict()})
            return [started, *self._start_hand(state, state.dealer)]
        if phase == "returns":
            return self._returns(state)
        if phase == "pickup":
            return self._pickup(state)
        if phase == "trick_complete":
            return [self._trick_won(state)]
        if phase == "scoring":
            return [self._hand_scored(state)]
        if phase == "hand_over":
            return self._after_hand(state)
        return []

    def _start_hand(self, state: SergeantMajorState, dealer: int) -> list[Draft]:
        ace_high = state.config.ace_high
        hand_no = state.hand_no + 1
        targets = targets_for(dealer)
        plan = pass_plan(state.last_diffs, targets) if state.last_diffs else []
        hands, kitty = self._deal(state.seed, hand_no, dealer)
        dealt = [card for hand in hands for card in hand] + list(kitty)
        if [len(h) for h in hands] != [HAND_SIZE] * 3 or len(kitty) != KITTY_SIZE or len(set(dealt)) != 52:
            raise ValueError("a deal must be 16 cards to each seat and 4 to the kitty, all distinct")
        started = {"hand_no": hand_no, "dealer": dealer, "targets": targets, "pass_plan": plan}
        return [
            Draft("hand_started", started),
            *(Draft("dealt", {"seat": s, "cards": sort_cards(hands[s], ace_high)}, only(s)) for s in SEATS),
            Draft("kitty_set", {"cards": sort_cards(kitty, ace_high)}, NOBODY),
        ]

    def _returns(self, state: SergeantMajorState) -> list[Draft]:
        current = state.pass_plan[state.pass_round]
        giver = current["giver"]
        drafts = []
        for receiver, count in current["gives"]:
            back = self._highest_per_suit(state.hands[receiver], state.received[receiver], state.config.ace_high)
            drafts.append(Draft("cards_returned", {"from": receiver, "to": giver, "cards": back}, only(receiver, giver)))
            drafts.append(Draft("trade_completed", {"giver": giver, "receiver": receiver, "count": count}))
        return drafts

    @staticmethod
    def _highest_per_suit(hand: Sequence[str], received: Sequence[str], ace_high: bool) -> list[str]:
        """For each card received, the receiver's highest card of that suit (the hand already includes it)."""
        back: list[str] = []
        for suit, count in Counter(suit_of(c) for c in received).items():
            in_suit = sorted((c for c in hand if suit_of(c) == suit), key=lambda c: rank_value(c, ace_high))
            back.extend(in_suit[-count:])
        return sort_cards(back, ace_high)

    def _pickup(self, state: SergeantMajorState) -> list[Draft]:
        dealer = state.dealer
        kitty = list(state.kitty)
        return [
            Draft("kitty_taken", {"seat": dealer, "cards": kitty}, only(dealer)),
            *self._reveals(state, kitty),
            Draft("dealer_took_kitty", {"seat": dealer, "count": KITTY_SIZE}),
        ]

    def _reveals(self, state: SergeantMajorState, kitty: Sequence[str]) -> list[Draft]:
        """A dealer who was down, and so returned its best cards in some suits, must privately show the trading
        partner any kitty cards in those suits that beat the lowest card it returned there."""
        ace_high = state.config.ace_high
        shown: dict[int, set[str]] = {}
        for trade in state.trades:
            if trade["receiver"] != state.dealer:
                continue
            for suit in {suit_of(c) for c in trade["given"]}:
                floor = min(rank_value(c, ace_high) for c in trade["returned"] if suit_of(c) == suit)
                higher = {c for c in kitty if suit_of(c) == suit and rank_value(c, ace_high) > floor}
                if higher:
                    shown.setdefault(trade["giver"], set()).update(higher)
        drafts = []
        for giver, cards in sorted(shown.items()):
            payload = {"seat": state.dealer, "to": giver, "cards": sort_cards(cards, ace_high)}
            drafts.append(Draft("kitty_revealed", payload, only(state.dealer, giver)))
            # Seat numbers are visible, so a private event with no public counterpart would show up as a gap in
            # `seq`. At a real table the third player would see cards being shown, just not which ones.
            drafts.append(Draft("kitty_shown", {"seat": state.dealer, "to": giver, "count": len(cards)}))
        return drafts

    def _trick_won(self, state: SergeantMajorState) -> Draft:
        ace_high = state.config.ace_high
        trick = state.current_trick
        led = suit_of(trick[0][1])
        trumps = [play for play in trick if suit_of(play[1]) == state.trump]
        if trumps:
            pool, why = trumps, "highest trump"
        else:
            pool, why = [play for play in trick if suit_of(play[1]) == led], f"highest card of the suit led ({SUIT_NAMES[led]})"
        winner, card = max(pool, key=lambda play: rank_value(play[1], ace_high))
        payload = {
            "trick": state.trick_no + 1,
            "seat": winner,
            "card": card,
            "plays": [list(play) for play in trick],
            "reason": f"won with {card}: {why}",
        }
        return Draft("trick_won", payload)

    def _hand_scored(self, state: SergeantMajorState) -> Draft:
        diffs = [state.tricks_won[s] - state.targets[s] for s in SEATS]
        payload = {
            "hand_no": state.hand_no,
            "tricks": list(state.tricks_won),
            "targets": list(state.targets),
            "diffs": diffs,
            "scores": [state.scores[s] + diffs[s] for s in SEATS],
        }
        return Draft("hand_scored", payload)

    def _after_hand(self, state: SergeantMajorState) -> list[Draft]:
        cfg = state.config
        reason, winners = None, None
        if cfg.end == "fixed_hands" and state.hands_played >= cfg.hands:
            reason = "fixed_hands"
        elif cfg.end == "tricks_in_hand" and max(state.tricks_won) >= cfg.win_tricks:
            reason = "tricks_in_hand"
            winners = [s for s in SEATS if state.tricks_won[s] >= cfg.win_tricks]
        elif state.hands_played >= cfg.max_hands:
            reason = "max_hands"
        if reason is None:
            return self._start_hand(state, left_of(state.dealer))
        if winners is None:
            best = max(state.scores)
            winners = [s for s in SEATS if state.scores[s] == best]
        return [Draft("game_over", {"reason": reason, "winners": winners, "scores": list(state.scores)})]

    # ---- state transitions ---------------------------------------------------------------------------------------

    def evolve(self, state: SergeantMajorState, event: Event) -> None:
        p, kind = event.payload, event.type
        discard_first = state.config.kitty_order == "discard_first"
        if kind == "hand_started":
            state.start_hand(p["hand_no"], p["dealer"], p["targets"], p["pass_plan"])
            state.phase = "dealing"
        elif kind == "dealt":
            state.hands[p["seat"]] = list(p["cards"])
        elif kind == "kitty_set":
            state.kitty = list(p["cards"])
            state.phase = "passing" if state.pass_plan else "trump"
        elif kind == "cards_given":
            self._move(state, p["from"], p["to"], p["cards"])
            state.received[p["to"]] = list(p["cards"])
            if len(state.received) == len(state.pass_plan[state.pass_round]["gives"]):
                state.phase = "returns"
        elif kind == "cards_returned":
            self._move(state, p["from"], p["to"], p["cards"])
            given = list(state.received[p["from"]])
            state.trades.append({"giver": p["to"], "receiver": p["from"], "given": given, "returned": list(p["cards"])})
            state.returned.append(p["from"])
            if len(state.returned) == len(state.received):
                state.pass_round += 1
                state.received, state.returned = {}, []
                state.phase = "passing" if state.pass_round < len(state.pass_plan) else "trump"
        elif kind == "trump_named":
            state.trump = p["suit"]
            state.phase = "discard" if discard_first else "pickup"
        elif kind == "discarded":
            for card in p["cards"]:
                state.hands[p["seat"]].remove(card)
            state.discards = list(p["cards"])
            state.phase = "pickup" if discard_first else "play"
        elif kind == "kitty_taken":
            state.hands[p["seat"]] = sort_cards(state.hands[p["seat"]] + list(p["cards"]), state.config.ace_high)
            state.kitty = []
            state.phase = "play" if discard_first else "discard"
        elif kind == "card_played":
            state.hands[p["seat"]].remove(p["card"])
            state.current_trick.append([p["seat"], p["card"]])
            state.played.append(p["card"])
            if len(state.current_trick) == 3:
                state.phase = "trick_complete"
        elif kind == "trick_won":
            state.tricks_won[p["seat"]] += 1
            state.trick_no += 1
            state.leader = p["seat"]
            state.current_trick = []
            state.phase = "scoring" if state.trick_no == TRICKS_PER_HAND else "play"
        elif kind == "hand_scored":
            state.scores = list(p["scores"])
            state.last_diffs = list(p["diffs"])
            state.hands_played += 1
            state.phase = "hand_over"
        elif kind == "game_over":
            state.winners = list(p["winners"])
            state.phase = "game_over"
        # game_started, trade_completed, dealer_discarded, kitty_revealed, kitty_shown and dealer_took_kitty change
        # no state.

    @staticmethod
    def _move(state: SergeantMajorState, giver: int, receiver: int, cards: Sequence[str]) -> None:
        for card in cards:
            state.hands[giver].remove(card)
        state.hands[receiver] = sort_cards(state.hands[receiver] + list(cards), state.config.ace_high)

    # ---- seat views ----------------------------------------------------------------------------------------------

    def project(self, events: Sequence[Event], seat: int) -> dict[str, Any]:
        view: dict[str, Any] = {
            "game": self.id,
            "seat": seat,
            "neighbors": {"left": left_of(seat), "right": right_of(seat)},
            "config": None,
            "scores": [0, 0, 0],
            "past_hands": [],
            "result": None,
            **self._fresh_hand(),
        }
        hand: list[str] = []
        ace_high = True
        for event in events:
            p, kind = event.payload, event.type
            if kind == "game_started":
                view["config"] = dict(p["config"])
                ace_high = p["config"]["ace"] == "high"
            elif kind == "hand_started":
                if view["hand_no"]:
                    view["past_hands"].append({key: view[key] for key in self._ARCHIVED})
                view.update(self._fresh_hand(), hand_no=p["hand_no"], dealer=p["dealer"], targets=list(p["targets"]),
                            pass_plan=copy.deepcopy(p["pass_plan"]))
                hand = []
            elif kind == "dealt" and p["seat"] == seat:
                hand = list(p["cards"])
            elif kind in ("cards_given", "cards_returned"):
                if p["from"] == seat:
                    hand = [c for c in hand if c not in p["cards"]]
                if p["to"] == seat:
                    hand += p["cards"]
                view["private"].append({"type": kind, **copy.deepcopy(p)})
            elif kind == "discarded" and p["seat"] == seat:
                hand = [c for c in hand if c not in p["cards"]]
                view["private"].append({"type": kind, **copy.deepcopy(p)})
            elif kind == "kitty_taken" and p["seat"] == seat:
                hand += p["cards"]
                view["private"].append({"type": kind, **copy.deepcopy(p)})
            elif kind == "kitty_revealed":
                view["private"].append({"type": kind, **copy.deepcopy(p)})
            elif kind == "trade_completed":
                view["trades"].append(dict(p))
            elif kind == "trump_named":
                view["trump"] = p["suit"]
            elif kind == "card_played":
                if p["seat"] == seat:
                    hand.remove(p["card"])
                view["current_trick"].append({"seat": p["seat"], "card": p["card"]})
            elif kind == "trick_won":
                plays = [{"seat": s, "card": c} for s, c in p["plays"]]
                view["tricks"].append({"trick": p["trick"], "plays": plays, "winner": p["seat"], "reason": p["reason"]})
                view["tricks_won"][p["seat"]] += 1
                view["current_trick"] = []
            elif kind == "hand_scored":
                view["scores"] = list(p["scores"])
                view["hand_result"] = {key: list(p[key]) for key in ("tricks", "targets", "diffs")}
            elif kind == "game_over":
                view["result"] = {"reason": p["reason"], "winners": list(p["winners"]), "scores": list(p["scores"])}
        view["my_hand"] = sort_cards(hand, ace_high)
        return view

    _ARCHIVED = ("hand_no", "dealer", "targets", "trump", "pass_plan", "trades", "private", "tricks", "tricks_won",
                 "hand_result")

    @staticmethod
    def _fresh_hand() -> dict[str, Any]:
        return {
            "hand_no": 0,
            "dealer": None,
            "targets": None,
            "trump": None,
            "pass_plan": [],
            "trades": [],
            "private": [],
            "current_trick": [],
            "tricks": [],
            "tricks_won": [0, 0, 0],
            "hand_result": None,
            "my_hand": [],
        }

    # ---- text ----------------------------------------------------------------------------------------------------

    def render(self, view: dict[str, Any], history: str = "full", pretty: bool = False) -> str:
        seat = view["seat"]
        show = pretty_card if pretty else display_code

        def who(s: int) -> str:
            return "you" if s == seat else f"seat {s}"

        def by_seat(values: Sequence[Any]) -> str:
            return ", ".join(f"{who(s)} {v}" for s, v in enumerate(values))

        def trick_line(trick: Mapping[str, Any]) -> str:
            plays = ", ".join(f"{who(p['seat'])} {show(p['card'])}" for p in trick["plays"])
            winning = next(p["card"] for p in trick["plays"] if p["seat"] == trick["winner"])
            reason = trick["reason"].replace(winning, show(winning))
            return f"  {trick['trick']}. {plays} -> {who(trick['winner'])} ({reason})"

        def private_lines(entries: Sequence[Mapping[str, Any]]) -> list[str]:
            events = [Event(-1, e["type"], {k: v for k, v in e.items() if k != "type"}, None) for e in entries]
            return ["  " + self.describe(e, seat, pretty) for e in events]

        config = view.get("config") or {}
        lines = [f"You are seat {seat}. Seat {view['neighbors']['left']} is on your left and plays after you; "
                 f"seat {view['neighbors']['right']} is on your right."]
        if view["hand_no"]:
            of = f" of {config['hands']}" if config.get("end") == "fixed_hands" else ""
            trumps = f"{SUIT_NAMES[view['trump']]} ({view['trump']})" if view["trump"] else "not named yet"
            lines += [
                f"Hand {view['hand_no']}{of}. Dealer: {who(view['dealer'])}. Targets: {by_seat(view['targets'])}.",
                f"Trumps: {trumps}. Tricks won this hand: {by_seat(view['tricks_won'])}.",
            ]
        lines.append(f"Scores so far: {by_seat(view['scores'])}.")
        suits = []
        for suit in SUITS:
            cards = [show(c) for c in view["my_hand"] if suit_of(c) == suit]
            suits.append(f"{SUIT_NAMES[suit]}: {' '.join(cards) if cards else '-'}")
        lines.append(f"Your cards ({len(view['my_hand'])}): " + " | ".join(suits))
        if view["private"]:
            lines += ["Private to you this hand:", *private_lines(view["private"])]
        tricks = view["tricks"] if history == "full" else view["tricks"][-1:]
        if tricks:
            omitted = len(view["tricks"]) - len(tricks)
            lines.append("Completed tricks this hand" + (f" (last one; {omitted} earlier not shown)" if omitted else "") + ":")
            lines += [trick_line(t) for t in tricks]
        if view["current_trick"]:
            plays = ", ".join(f"{who(p['seat'])} played {show(p['card'])}" for p in view["current_trick"])
            lines.append(f"Current trick: {plays}.")
        if history == "full" and view["past_hands"]:
            lines.append("Previous hands:")
            for past in view["past_hands"]:
                result = past["hand_result"]
                summary = by_seat(f"{t}/{g} ({d:+d})" for t, g, d in zip(result["tricks"], result["targets"],
                                                                        result["diffs"])) if result else "unfinished"
                trumps = SUIT_NAMES[past["trump"]] if past["trump"] else "-"
                lines.append(f" Hand {past['hand_no']}: dealer {who(past['dealer'])}, trumps {trumps}; "
                             f"tricks/target: {summary}")
                lines += private_lines(past["private"])
                lines += [trick_line(t) for t in past["tricks"]]
        if view.get("result"):
            result = view["result"]
            lines.append(f"Game over ({result['reason']}). Winner: {', '.join(who(s) for s in result['winners'])}.")
        return "\n".join(lines)

    def facts(self, view: dict[str, Any]) -> list[str]:
        """Plain facts for the decision at hand, derived only from this seat's view (nothing hidden). A human sees
        them at a glance on the table; spelling them out spares models simple misreadings."""
        space = view.get("action_space")
        if not space or view.get("game_over"):
            return []
        seat, hand, trump = view["seat"], view["my_hand"], view["trump"]
        ace_high = (view.get("config") or {}).get("ace", "high") == "high"

        def rank(card: str) -> int:
            return rank_value(card, ace_high)

        def who(s: int) -> str:
            return "you" if s == seat else f"seat {s}"

        lengths = ", ".join(f"{SUIT_NAMES[s]} {sum(1 for c in hand if suit_of(c) == s)}" for s in SUITS)
        facts = []
        if space["kind"] in ("trump", "discard", "give"):
            facts.append(f"Your cards per suit: {lengths}.")
        if space["kind"] == "give":
            facts.append("For each card you give, the receiver must give back their highest card of that suit; if your "
                         "card is higher than every card they hold in that suit, the same card comes straight back.")
        if space["kind"] == "discard":
            facts.append(f"Trumps are {SUIT_NAMES[trump]}. The four kitty cards join your hand after you discard."
                         if (view.get("config") or {}).get("kitty_order", "discard_first") == "discard_first"
                         else f"Trumps are {SUIT_NAMES[trump]}.")
        if space["kind"] != "play":
            return facts

        target, won = view["targets"][seat], view["tricks_won"][seat]
        left = TRICKS_PER_HAND - len(view["tricks"])
        facts.append(f"You have won {won} trick(s) of your target {target}; {left} trick(s) are left in this hand, "
                     f"including this one. Every trick you win is worth one point to you.")
        holding = sum(1 for c in hand if suit_of(c) == trump)
        facts.append(f"Trumps are {SUIT_NAMES[trump]}; you hold {holding} trump card(s).")
        trick = view["current_trick"]
        if not trick:
            facts.append("You lead this trick: you may play any card, and the others must follow your suit if they can.")
            return facts
        led = suit_of(trick[0]["card"])
        trumped = [p for p in trick if suit_of(p["card"]) == trump]
        best = max(trumped or [p for p in trick if suit_of(p["card"]) == led], key=lambda p: rank(p["card"]))
        why = "the highest trump played" if trumped else "the highest card of the suit led; no trump played"
        facts.append(f"Suit led: {SUIT_NAMES[led]}. Winning so far: {who(best['seat'])} with "
                     f"{display_code(best['card'])} ({why}).")
        last = len(trick) == 2
        facts.append("You play last in this trick." if last else f"{who(left_of(seat)).capitalize()} plays after you.")

        def beats(card: str) -> bool:
            if suit_of(card) == suit_of(best["card"]):
                return rank(card) > rank(best["card"])
            return suit_of(card) == trump

        winners = [display_code(c) for c in space["options"] if beats(c)]
        losers = [display_code(c) for c in space["options"] if not beats(c)]
        if winners:
            later = "" if last else " (the player after you could still beat it)"
            facts.append(f"Your legal cards that would beat {display_code(best['card'])}: {', '.join(winners)}{later}. "
                         f"Cards that would not: {', '.join(losers) or 'none'}.")
        else:
            facts.append(f"None of your legal cards can beat {display_code(best['card'])}.")
        return facts

    def describe(self, event: Event, viewer: int | None = None, pretty: bool = True) -> str:
        p, kind = event.payload, event.type
        show = pretty_card if pretty else display_code

        def who(seat: int) -> str:
            return "You" if seat == viewer else f"Seat {seat}"

        def cards(codes: Sequence[str]) -> str:
            return " ".join(show(c) for c in codes)

        if kind == "game_started":
            return "Sergeant Major begins"
        if kind == "hand_started":
            targets = ", ".join(f"{who(s)} {t}" for s, t in enumerate(p["targets"]))
            return f"Hand {p['hand_no']}: {who(p['dealer'])} dealt. Targets: {targets}"
        if kind == "dealt":
            return f"Dealt to {who(p['seat'])}: {cards(p['cards'])}"
        if kind == "kitty_set":
            return f"Kitty: {cards(p['cards'])}"
        if kind == "cards_given":
            return f"{who(p['from'])} gave {cards(p['cards'])} to {who(p['to'])}"
        if kind == "cards_returned":
            return f"{who(p['from'])} returned {cards(p['cards'])} to {who(p['to'])}"
        if kind == "trade_completed":
            if viewer in (p["giver"], p["receiver"]):
                return f"Everyone sees that {who(p['giver']).lower()} traded {p['count']} card(s) with {who(p['receiver']).lower()}"
            return f"{who(p['giver'])} traded {p['count']} card(s) with {who(p['receiver'])}"
        if kind == "trump_named":
            return f"{who(p['seat'])} named trumps: {SUIT_NAMES[p['suit']]} {SUIT_SYMBOLS[p['suit']]}"
        if kind == "discarded":
            return f"{who(p['seat'])} discarded {cards(p['cards'])}"
        if kind == "dealer_discarded":
            if viewer == p["seat"]:
                return f"Everyone sees that you discarded {p['count']} cards face down"
            return f"{who(p['seat'])} discarded {p['count']} cards face down"
        if kind == "kitty_taken":
            return f"{who(p['seat'])} took the kitty: {cards(p['cards'])}"
        if kind == "kitty_revealed":
            return f"{who(p['seat'])} showed {who(p['to'])} {cards(p['cards'])} from the kitty"
        if kind == "kitty_shown":
            if viewer in (p["seat"], p["to"]):
                return f"Everyone sees that {who(p['seat']).lower()} showed {who(p['to']).lower()} {p['count']} card(s)"
            return f"{who(p['seat'])} showed {who(p['to'])} {p['count']} card(s) from the kitty"
        if kind == "dealer_took_kitty":
            if viewer == p["seat"]:
                return "Everyone sees that you took the kitty"
            return f"{who(p['seat'])} took the kitty"
        if kind == "card_played":
            return f"{who(p['seat'])} played {show(p['card'])}"
        if kind == "trick_won":
            return f"Trick {p['trick']}: {who(p['seat'])} {p['reason'].replace(p['card'], show(p['card']))}"
        if kind == "hand_scored":
            parts = [f"{who(s)} {p['tricks'][s]}/{p['targets'][s]} ({p['diffs'][s]:+d})" for s in SEATS]
            return f"Hand {p['hand_no']} result: " + ", ".join(parts)
        if kind == "game_over":
            return f"Game over ({p['reason']}). Winner: " + ", ".join(who(s) for s in p["winners"])
        return kind
