"""Rule-by-rule tests for Sergeant Major, using stacked deals so each scenario is exact."""

import pytest

from bots.random_bot import RandomBot
from engine.core import Action, GameSession, IllegalAction
from engine.core.cards import make_deck
from engine.games.sergeant_major import SergeantMajor, SergeantMajorConfig
from engine.games.sergeant_major.audit import cards_mentioned, check_no_leaks
from engine.games.sergeant_major.game import pass_plan, standard_deal, targets_for

SPADES = [r + "S" for r in "23456789TJQKA"]
HEARTS = [r + "H" for r in "23456789TJQKA"]


def build_deal(fixed, kitty=()):
    """Complete a partial deal: fixed cards stay put; remaining cards fill seats 0, 1, 2, then the kitty, in deck order."""
    used = {c for cards in fixed.values() for c in cards} | set(kitty)
    rest = [c for c in make_deck() if c not in used]
    hands = [list(fixed.get(s, [])) for s in range(3)]
    for hand in hands:
        while len(hand) < 16:
            hand.append(rest.pop(0))
    kitty = list(kitty) + [rest.pop(0) for _ in range(4 - len(kitty))]
    assert not rest
    return hands, kitty


def stacked(deals):
    """A game whose hand N uses deals[N] when given, otherwise the normal shuffle."""
    return SergeantMajor(deal_fn=lambda seed, hand_no, dealer: deals.get(hand_no) or standard_deal(seed, hand_no, dealer))


def next_hand_session(game, last_diffs, previous_dealer, config=None):
    """A session that starts at hand 2, as if hand 1 had just ended with `last_diffs`."""
    config = config or {}
    state = game.setup(config, seed=1)
    state.hand_no, state.hands_played, state.dealer = 1, 1, previous_dealer
    state.last_diffs, state.scores, state.phase = list(last_diffs), list(last_diffs), "hand_over"
    return GameSession(game, config, 1, state=state)


def finish_with_random_bots(session, seed=0):
    bots = [RandomBot(seed + s) for s in range(3)]
    while not session.status.over:
        seat = session.status.to_act[0]
        session.act(seat, bots[seat].choose(session.view(seat), session.action_space(seat)))


def private_types(view):
    return [entry["type"] for entry in view["private"]]


# ---- deal, targets, rotation -----------------------------------------------------------------------------------


def test_deal_targets_and_first_decision():
    session = GameSession(SergeantMajor(), {}, seed=7)
    state = session.state
    assert [len(h) for h in state.hands] == [16, 16, 16] and len(state.kitty) == 4
    assert targets_for(0) == [8, 5, 3] and state.targets == [8, 5, 3]
    assert session.status.phase == "trump" and session.status.to_act == (0,)  # no passing on the first hand
    assert session.view(1)["config"]["kitty_order"] == "discard_first"


def test_dealer_rotates_left_and_targets_cycle_8_3_5():
    session = GameSession(SergeantMajor(), {"hands": 3}, seed=3)
    finish_with_random_bots(session)
    starts = [e.payload for e in session.events if e.type == "hand_started"]
    assert [s["dealer"] for s in starts] == [0, 1, 2]
    assert [s["targets"][0] for s in starts] == [8, 3, 5]
    over = session.events[-1]
    assert over.type == "game_over" and over.payload["reason"] == "fixed_hands"
    scores = session.state.scores
    assert sum(scores) == 0 and over.payload["winners"] == [s for s in range(3) if scores[s] == max(scores)]


# ---- passing -----------------------------------------------------------------------------------------------------


def test_pass_plans():
    assert pass_plan([0, 0, 0], [8, 5, 3]) == []
    assert pass_plan([2, -2, 0], [8, 5, 3]) == [{"giver": 0, "gives": [[1, 2]]}]
    assert pass_plan([3, -1, -2], [8, 5, 3]) == [{"giver": 0, "gives": [[1, 1], [2, 2]]}]
    # Two up players: the one with the higher target for the coming hand trades first.
    assert pass_plan([2, 1, -3], [3, 8, 5]) == [{"giver": 1, "gives": [[2, 1]]}, {"giver": 0, "gives": [[2, 2]]}]


def test_receiver_returns_highest_of_suit_or_the_same_card_when_void():
    # Seat 1 holds hearts QH 5H and no clubs. Seat 0 is up two and gives 2H and 3C.
    seat1 = ["QH", "5H", "AD"] + SPADES
    hands, kitty = build_deal({0: ["2H", "3C"], 1: seat1})
    session = next_hand_session(stacked({2: (hands, kitty)}), [2, -2, 0], previous_dealer=2)

    assert session.status.phase == "passing" and session.status.to_act == (0,)
    space = session.action_space(0)
    assert space.k == 2 and space.context == {"to": 1}

    session.act(0, Action("give", ("2H", "3C")))
    state = session.state
    assert {"QH", "3C"} <= set(state.hands[0]) and "2H" not in state.hands[0]
    assert "2H" in state.hands[1] and not {"QH", "3C"} & set(state.hands[1])
    assert session.status.phase == "trump"

    assert private_types(session.view(0)) == ["cards_given", "cards_returned"]
    bystander = session.view(2)
    assert bystander["private"] == [] and bystander["trades"] == [{"giver": 0, "receiver": 1, "count": 2}]
    assert not {"2H", "QH", "3C"} & cards_mentioned(bystander)
    check_no_leaks(session)


def test_several_cards_of_one_suit_return_that_many_highest():
    hands, kitty = build_deal({0: ["5H", "7H"], 1: ["QH", "2H"] + SPADES[:13] + ["AD"]})
    session = next_hand_session(stacked({2: (hands, kitty)}), [2, -2, 0], previous_dealer=2)
    session.act(0, Action("give", ("5H", "7H")))
    returned = next(e for e in session.events if e.type == "cards_returned").payload["cards"]
    assert returned == ["QH", "7H"]


def test_two_up_players_trade_in_target_order():
    session = next_hand_session(SergeantMajor(), [1, 2, -3], previous_dealer=2)  # coming targets: [8, 5, 3]
    assert session.state.pass_plan == [{"giver": 0, "gives": [[2, 1]]}, {"giver": 1, "gives": [[2, 2]]}]
    assert session.status.to_act == (0,)
    session.act(0, Action("give", tuple(session.state.hands[0][:1])))
    assert session.status.phase == "passing" and session.status.to_act == (1,)
    assert session.action_space(1).k == 2
    session.act(1, Action("give", tuple(session.state.hands[1][:2])))
    assert session.status.phase == "trump"
    check_no_leaks(session)


# ---- trumps, kitty, reveal ---------------------------------------------------------------------------------------


def test_dealer_who_was_down_shows_higher_kitty_cards_to_the_trader():
    # Seat 0 deals hand 2 after being down 2; seat 1 was up 2 and gives 3H 5D.
    seat0 = ["9H", "4H", "AD"] + SPADES
    hands, kitty = build_deal({0: seat0, 1: ["3H", "5D"]}, kitty=["KH", "2D", "2C", "3C"])
    session = next_hand_session(stacked({2: (hands, kitty)}), [-2, 2, 0], previous_dealer=2)

    session.act(1, Action("give", ("3H", "5D")))
    returned = next(e for e in session.events if e.type == "cards_returned").payload["cards"]
    assert returned == ["9H", "AD"]

    session.act(0, Action("trump", "S"))
    session.act(0, Action("discard", ("2S", "3S", "4S", "5S")))
    reveals = [e for e in session.events if e.type == "kitty_revealed"]
    assert len(reveals) == 1
    assert reveals[0].payload == {"seat": 0, "to": 1, "cards": ["KH"]}  # 2D does not beat the returned AD
    assert reveals[0].visible_to == frozenset({0, 1})
    assert "KH" not in cards_mentioned(session.view(2))
    assert len(session.state.hands[0]) == 16 and session.status.phase == "play"
    check_no_leaks(session)


def test_no_trump_is_not_allowed_and_discards_must_be_four_distinct_cards():
    session = GameSession(SergeantMajor(), {}, seed=11)
    with pytest.raises(IllegalAction, match="not a legal trump"):
        session.act(0, Action("trump", "NT"))
    session.act(0, Action("trump", "H"))
    card = session.state.hands[0][0]
    with pytest.raises(IllegalAction, match="distinct"):
        session.act(0, Action("discard", (card, card, card, card)))
    with pytest.raises(IllegalAction, match="exactly 4"):
        session.act(0, Action("discard", (card,)))


def test_pickup_first_variant_takes_kitty_before_discarding():
    session = GameSession(SergeantMajor(), {"kitty_order": "pickup_first"}, seed=5)
    session.act(0, Action("trump", "D"))
    assert session.status.phase == "discard" and len(session.state.hands[0]) == 20
    session.act(0, Action("discard", tuple(session.state.hands[0][:4])))
    assert len(session.state.hands[0]) == 16 and session.status.phase == "play"
    check_no_leaks(session)


# ---- trick play --------------------------------------------------------------------------------------------------


def test_follow_suit_trumping_and_trick_winner():
    # Seat 2 has no spades; seat 1 (dealer's left) leads AS; seat 0 must follow with a spade.
    seat2 = HEARTS + ["2C", "3C", "4C"]
    hands, kitty = build_deal({1: ["AS"], 0: ["KS"], 2: seat2})
    session = GameSession(stacked({1: (hands, kitty)}), {}, seed=1)
    session.act(0, Action("trump", "H"))
    session.act(0, Action("discard", tuple(c for c in session.state.hands[0] if c[1] == "D")[:4]))

    assert session.status.to_act == (1,)
    session.act(1, Action("play", "AS"))
    space = session.action_space(2)
    assert "no spades" in space.note and set(space.options) == set(session.state.hands[2])
    session.act(2, Action("play", "2H"))

    with pytest.raises(IllegalAction, match="must follow suit"):
        session.act(0, Action("play", next(c for c in session.state.hands[0] if c[1] != "S")))
    session.act(0, Action("play", "KS"))

    won = next(e for e in session.events if e.type == "trick_won").payload
    assert won["seat"] == 2 and won["reason"] == "won with 2H: highest trump"
    assert session.status.to_act == (2,)  # the winner leads next
    assert session.view(0)["tricks"][0]["plays"] == [
        {"seat": 1, "card": "AS"}, {"seat": 2, "card": "2H"}, {"seat": 0, "card": "KS"}
    ]


def test_game_ends_when_a_player_takes_twelve_tricks():
    # Seat 1 holds every spade plus three aces; with spades trumps it wins all 16 tricks whatever anyone plays.
    hands, kitty = build_deal({1: SPADES + ["AH", "AD", "AC"]})
    session = GameSession(stacked({1: (hands, kitty)}), {"end": "tricks_in_hand"}, seed=2)
    session.act(0, Action("trump", "S"))
    session.act(0, Action("discard", tuple(session.state.hands[0][:4])))
    finish_with_random_bots(session)
    scored = next(e for e in session.events if e.type == "hand_scored").payload
    assert scored["tricks"] == [0, 16, 0] and scored["diffs"] == [-8, 11, -3]
    assert session.events[-1].payload == {"reason": "tricks_in_hand", "winners": [1], "scores": [-8, 11, -3]}


# ---- views and config --------------------------------------------------------------------------------------------


def test_previous_hands_are_archived_in_the_view():
    session = GameSession(SergeantMajor(), {"hands": 3}, seed=9)
    finish_with_random_bots(session)
    view = session.view(0)
    assert [h["hand_no"] for h in view["past_hands"]] == [1, 2]
    assert all(len(h["tricks"]) == 16 and sum(h["tricks_won"]) == 16 for h in view["past_hands"])
    assert view["hand_no"] == 3 and view["result"]["reason"] == "fixed_hands"


def test_seed_never_appears_in_any_event():
    session = GameSession(SergeantMajor(), {}, seed=424242)
    assert all("424242" not in str(e.payload) for e in session.events)


def test_config_validation_and_rules_text():
    with pytest.raises(ValueError, match="unknown"):
        SergeantMajorConfig.from_dict({"jokers": True})
    with pytest.raises(ValueError):
        SergeantMajorConfig.from_dict({"kitty_order": "sideways"})
    text = SergeantMajor().rules_text({"kitty_order": "pickup_first", "hands": 6})
    assert "takes the four kitty cards, then discards" in text and "6 hands" in text and "8 tricks" in text


def test_private_kitty_reveal_has_a_public_counterpart():
    # Event numbers are visible to everyone, so a private event without a public twin would leak via the gap.
    seat0 = ["9H", "4H", "AD"] + SPADES
    hands, kitty = build_deal({0: seat0, 1: ["3H", "5D"]}, kitty=["KH", "2D", "2C", "3C"])
    session = next_hand_session(stacked({2: (hands, kitty)}), [-2, 2, 0], previous_dealer=2)
    session.act(1, Action("give", ("3H", "5D")))
    session.act(0, Action("trump", "S"))
    session.act(0, Action("discard", ("2S", "3S", "4S", "5S")))
    shown = [e for e in session.events if e.type == "kitty_shown"]
    assert len(shown) == 1 and shown[0].visible_to is None and shown[0].payload == {"seat": 0, "to": 1, "count": 1}


def test_heuristic_bot_beats_random_play():
    from bots.heuristic import HeuristicBot
    from bots.selfplay import play_game

    heuristic_total = random_total = 0
    for seed in range(30):
        seat = seed % 3  # rotate the heuristic through every seat
        bots = [HeuristicBot() if s == seat else RandomBot(seed * 3 + s) for s in range(3)]
        scores = play_game(SergeantMajor(), {"hands": 3}, seed, bots).state.scores
        heuristic_total += scores[seat]
        random_total += sum(scores) - scores[seat]
    assert heuristic_total / 30 > random_total / 60 + 2


def test_facts_spell_out_the_trick_for_the_seat_to_play():
    seat2 = HEARTS + ["2C", "3C", "4C"]
    hands, kitty = build_deal({1: ["AS"], 0: ["KS", "TS"], 2: seat2})
    game = stacked({1: (hands, kitty)})
    session = GameSession(game, {}, seed=1)
    session.act(0, Action("trump", "H"))
    assert any("Your cards per suit" in f for f in game.facts(session.view(0)))
    session.act(0, Action("discard", tuple(c for c in session.state.hands[0] if c[1] == "D")[:4]))
    assert any("You lead this trick" in f for f in game.facts(session.view(1)))
    session.act(1, Action("play", "AS"))
    facts = game.facts(session.view(2))  # void in spades, holds every heart (trumps)
    assert "Suit led: spades. Winning so far: seat 1 with AS (the highest card of the suit led; no trump played)." in facts
    assert any(f.startswith("Your legal cards that would beat AS: AH") for f in facts)
    session.act(2, Action("play", "2H"))
    facts = game.facts(session.view(0))
    assert "You play last in this trick." in facts
    assert "None of your legal cards can beat 2H." in facts
    assert not game.facts(session.view(1))  # not this seat's turn: nothing to say
    assert "10S" in game.render(session.view(0)) and "TS" not in game.render(session.view(0))


def test_rules_text_states_rank_order_and_card_codes():
    text = SergeantMajor().rules_text({})
    assert "A K Q J 10 9 8 7 6 5 4 3 2" in text and "10H = ten of hearts" in text and "any trump beats" in text
    assert "K Q J 10 9 8 7 6 5 4 3 2 A" in SergeantMajor().rules_text({"ace": "low"})
