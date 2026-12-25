"""Properties every game must satisfy, checked over random bot games."""

import json
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bots.random_bot import RandomBot
from bots.selfplay import play_game
from engine.core import Action, GameSession, IllegalAction
from engine.games.sergeant_major import SergeantMajor
from engine.games.sergeant_major.audit import check_conservation, check_no_leaks
from tests.toy_game import PassAndPlay

GAMES = [
    pytest.param(SergeantMajor, {"hands": 3}, id="sergeant_major"),
    pytest.param(SergeantMajor, {"hands": 3, "kitty_order": "pickup_first", "ace": "low"}, id="sergeant_major_variant"),
    pytest.param(PassAndPlay, {"rounds": 2}, id="toy"),
]
SEEDS = st.integers(min_value=0, max_value=2**32 - 1)


def random_bots(seed):
    return [RandomBot(seed * 3 + s) for s in range(3)]


@pytest.mark.parametrize("game_cls, config", GAMES)
@settings(max_examples=10, deadline=None)
@given(seed=SEEDS)
def test_replaying_the_action_log_reproduces_every_event(game_cls, config, seed):
    session = play_game(game_cls(), config, seed, random_bots(seed))
    replayed = GameSession.replay(game_cls(), config, seed, session.actions)
    assert [e.to_dict() for e in replayed.events] == [e.to_dict() for e in session.events]


@pytest.mark.parametrize("game_cls, config", GAMES)
@settings(max_examples=10, deadline=None)
@given(seed=SEEDS)
def test_state_rebuilds_from_the_event_log_alone(game_cls, config, seed):
    session = play_game(game_cls(), config, seed, random_bots(seed))
    assert GameSession.fold(game_cls(), config, seed, session.events) == session.state


@pytest.mark.parametrize("game_cls, config", GAMES)
@settings(max_examples=5, deadline=None)
@given(seed=SEEDS)
def test_views_are_json_and_illegal_actions_change_nothing(game_cls, config, seed):
    rng = random.Random(seed)

    def check(session):
        for seat in range(3):
            json.dumps(session.view(seat))
        status = session.status
        if status.over:
            return
        before = len(session.events)
        bystander = next(s for s in range(3) if s not in status.to_act)
        with pytest.raises(IllegalAction, match="not your turn"):
            session.act(bystander, session.action_space(status.to_act[0]).sample(rng))
        with pytest.raises(IllegalAction):
            session.act(status.to_act[0], Action("bogus", "XX"))
        assert len(session.events) == before

    play_game(game_cls(), config, seed, random_bots(seed), on_step=check)


@pytest.mark.parametrize("config", [{"hands": 3}, {"hands": 3, "kitty_order": "pickup_first"}])
@settings(max_examples=8, deadline=None)
@given(seed=SEEDS)
def test_sergeant_major_never_leaks_and_never_loses_a_card(config, seed):
    def audit(session):
        check_no_leaks(session)
        check_conservation(session)

    play_game(SergeantMajor(), config, seed, random_bots(seed), on_step=audit)
