"""Run and win values of a call: the arithmetic of forced runners, outs and walk-offs."""
import numpy as np
import pandas as pd
import pytest

from abs_judgment.config import PROCESSED
from abs_judgment.winvalue import DMAX, RMAX, CallValue, shift, walk

TABLE = PROCESSED / "pitch_table_mlb_2026.parquet"
COLS = ["game_pk", "at_bat_number", "pitch_number", "balls_before", "strikes_before", "outs_before", "base_state", "inning", "half",
        "events", "bat_score", "post_bat_score", "runs_rest_of_inning"]


def test_walk_forces_only_the_runners_it_must():
    assert walk(0) == (1, 0)
    assert walk(1) == (3, 0)
    assert walk(2) == (3, 0)
    assert walk(4) == (5, 0)
    assert walk(5) == (7, 0)
    assert walk(6) == (7, 0)
    assert walk(3) == (7, 0)
    assert walk(7) == (7, 1)


def test_shift_keeps_probability_and_adds_runs():
    d = np.zeros(RMAX + 1); d[0], d[2] = 0.75, 0.25
    out = shift(1, d)
    assert out.sum() == pytest.approx(1) and np.arange(RMAX + 1) @ out == pytest.approx(1.5)


@pytest.fixture(scope="module")
def model():
    if not TABLE.exists():
        pytest.skip("processed tables not built")
    return CallValue(pd.read_parquet(TABLE, columns=COLS))


def test_runs_depend_on_runners_and_outs(model):
    loaded = model.runs(3, 2, 2, 7)
    assert loaded == pytest.approx(1 + np.arange(RMAX + 1) @ model.rest[2, 7])  # a forced run, bases still loaded, against the third out
    assert 1.5 < loaded < 2.0
    assert model.runs(3, 2, 2, 0) < 0.4
    assert model.runs(0, 0, 2, 0) < model.runs(0, 0, 0, 0) < model.runs(0, 0, 0, 7)


def test_a_ball_never_hurts_the_hitter(model):
    assert all(model.runs(b, s, o, r) > 0 for b in range(4) for s in range(3) for o in range(3) for r in range(8))


def test_win_probability_edges(model):
    assert model.win[0, DMAX] == pytest.approx(0.5, abs=0.01)
    # bottom 9, tied, loaded, two out, 3-2: ball four wins it, strike three sends it to the 10th
    assert model.wins(17, 0, 3, 2, 2, 7) == pytest.approx(1 - model.win[18, DMAX])
    assert model.wins(6, 6, 0, 0, 0, 0) < model.wins(6, 0, 0, 0, 0, 0)
