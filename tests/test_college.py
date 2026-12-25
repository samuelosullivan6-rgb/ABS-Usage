"""College tables: base state, zone from height, call logic, and the college token count."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from abs_judgment.college import _apply, add_calls, base_states, height_inches, height_zone, is_acc_game, replay_reviews
from abs_judgment.policy import simulate_policy
from abs_judgment.statsapi import extract_game

FIX = Path(__file__).parent / "fixtures"


def feed(pk):
    with gzip.open(FIX / f"{pk}.json.gz", "rt") as f:
        return json.load(f)


def test_height_parsing_and_zone():
    assert height_inches("6' 1\"") == 73
    assert np.isnan(height_inches(None)) and np.isnan(height_inches("tall"))
    top, bot = height_zone(73)
    assert abs(top - 3.2546) < 1e-3 and abs(bot - 1.6425) < 1e-3  # the 2026 feed's values for a 6' 1" batter


def test_acc_membership_by_season():
    assert is_acc_game(6020, 6267, 2026)          # California and Stanford, members from the 2025 season
    assert not is_acc_game(6020, 6267, 2024)
    assert not is_acc_game(6042, 118, 2026)       # Clemson against a non-member


def test_base_state_ends_each_plate_appearance_where_the_feed_does():
    for pk in ("822724", "823452"):
        f = feed(pk)
        states = base_states(f)
        plays = f["liveData"]["plays"]["allPlays"]
        n = 0
        for prev, cur in zip(plays, plays[1:]):
            if (prev["about"]["inning"], prev["about"]["halfInning"]) != (cur["about"]["inning"], cur["about"]["halfInning"]):
                continue
            first = next((e for e in cur["playEvents"] if e.get("isPitch")), None)
            if first is None or first is not cur["playEvents"][0]:
                continue
            m = prev["matchup"]
            want = ("postOnFirst" in m) + 2 * ("postOnSecond" in m) + 4 * ("postOnThird" in m)
            assert states[(cur["atBatIndex"] + 1, first["index"])] == want
            n += 1
        assert n > 20


def test_apply_moves_a_runner_through_several_bases():
    # first to third on one event in two steps, batter to first
    on = _apply(1, [(9, {"start": "1B", "end": "2B"}), (9, {"start": "2B", "end": "3B"}), (5, {"start": None, "end": "1B"})])
    assert on == 1 + 4
    assert _apply(1, [(9, {"start": "1B", "end": None, "isOut": True})]) == 0


def test_abs_challenges_are_not_counted_as_replay():
    assert all(r["review_type"] != "MJ" for r in replay_reviews(feed("822724")))


def test_wrong_calls_and_the_side_they_hurt():
    base = {"challenged": False, "challenge_overturned": None, "bat_team": 1, "fld_team": 2}
    d = add_calls(pd.DataFrame([
        {**base, "call_code": "C", "is_strike": True, "abs_edge_in": 1.0},    # strike off the box: hurts the hitter
        {**base, "call_code": "B", "is_strike": False, "abs_edge_in": -0.5},  # ball on the box: hurts the battery
        {**base, "call_code": "C", "is_strike": True, "abs_edge_in": -0.5},   # right
        {**base, "call_code": "S", "is_strike": True, "abs_edge_in": 1.0},    # a swing is not a call
        {**base, "call_code": "B", "is_strike": False, "abs_edge_in": 1.0, "challenged": True, "challenge_overturned": True},
    ]))
    assert d.miss.tolist() == [True, True, False, False, True]
    assert d.team[d.miss].tolist() == [1, 2, 1]
    assert (d.e_signed[d.miss] > 0).all()


def test_starting_tokens_are_a_parameter():
    _, _, s2 = extract_game(feed("823452"))
    _, _, s3 = extract_game(feed("823452"), tokens_per_game=3)
    assert s3["sim_home_remaining_ruleA"] == s2["sim_home_remaining_ruleA"] + 1
    # six certain-looking losers for one team: it can lose exactly as many as it starts with
    o = pd.DataFrame({"game_pk": 1, "home_id": 1, "away_id": 2, "team": 1, "inning": range(1, 7), "half": "top",
                      "p": 0.99, "true_flip": False, "stake": 0.1})
    for k in (2, 3, 5):
        assert simulate_policy(o, "static", start_tokens=k)["challenges"] == k
