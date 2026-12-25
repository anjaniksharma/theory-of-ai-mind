import random

import pytest

from engine.core import Action, ChooseInt, ChooseK, ChooseOne
from engine.core.cards import make_deck, parse_card, parse_suit, pretty, rank_value, sort_cards


def test_deck_has_52_distinct_cards():
    deck = make_deck()
    assert len(deck) == 52 and len(set(deck)) == 52


def test_card_parsing_and_ranks():
    assert parse_card("10h") == "TH"
    assert parse_card(" qs ") == "QS"
    with pytest.raises(ValueError):
        parse_card("1S")
    assert parse_suit("hearts") == parse_suit("♥") == parse_suit("h") == "H"
    assert rank_value("AS") == 14 and rank_value("AS", ace_high=False) == 1
    assert pretty("TD") == "10♦"


def test_sort_groups_by_suit_highest_first():
    assert sort_cards(["2S", "AH", "KS", "3C"]) == ["KS", "2S", "AH", "3C"]
    assert sort_cards(["AS", "KS"], ace_high=False) == ["KS", "AS"]


def test_choose_one_validation_explains_the_rule():
    space = ChooseOne("play", ("KS", "2S"), note="must follow suit: spades led")
    assert space.validate(Action("play", "KS")) is None
    error = space.validate(Action("play", "AH"))
    assert "must follow suit" in error and "KS, 2S" in error
    assert "expected a 'play'" in space.validate(Action("give", "KS"))


def test_choose_k_validation():
    space = ChooseK("discard", ("AS", "KS", "QS", "JS", "TS"), 4)
    assert space.validate(Action("discard", ("AS", "KS", "QS", "JS"))) is None
    assert "exactly 4" in space.validate(Action("discard", ("AS",)))
    assert "distinct" in space.validate(Action("discard", ("AS", "AS", "KS", "QS")))
    assert "not legal" in space.validate(Action("discard", ("AS", "KS", "QS", "2C")))
    assert "list" in space.validate(Action("discard", "AS"))


def test_choose_int_validation():
    space = ChooseInt("bid", 0, 5)
    assert space.validate(Action("bid", 3)) is None
    assert space.validate(Action("bid", 6)) is not None
    assert space.validate(Action("bid", True)) is not None


def test_samples_are_always_valid_and_schemas_match_shape():
    rng = random.Random(0)
    spaces = [ChooseOne("trump", ("S", "H", "D", "C")), ChooseK("give", tuple(make_deck()[:10]), 3), ChooseInt("bid", 0, 4)]
    for space in spaces:
        for _ in range(50):
            assert space.validate(space.sample(rng)) is None
    schema = spaces[1].json_schema()
    assert schema["properties"]["kind"] == {"const": "give"}
    assert schema["properties"]["value"]["minItems"] == schema["properties"]["value"]["maxItems"] == 3


def test_action_round_trips_through_json_shape():
    action = Action("give", ("2C", "7D"))
    assert Action.from_dict(action.to_dict()) == action
