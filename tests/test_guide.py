"""The challenge guide's bar and token bookkeeping."""
import numpy as np
import pandas as pd

from abs_judgment.guide import kept, play, spot


def test_spots():
    #            3-2 empty, 1-2 man on 2nd, 0-0 loaded, 0-0 man on 1st, 0-0 man on 2nd, 2-0 empty, 0-2 man on 1st
    got = spot([3, 1, 0, 0, 0, 2, 0], [2, 2, 0, 0, 0, 0, 2], [0, 2, 7, 1, 2, 0, 1])
    assert got.tolist() == ["big", "big", "big", "small", "medium", "medium", "medium"]


def test_kept_is_the_marginal_value():
    V = np.zeros((2, 29, 25, 9, 3)); V[..., 1], V[..., 2] = 0.2, 0.3
    assert np.isclose(kept(V, 0, 5, 0, 1), 0.2) and np.isclose(kept(V, 1, 40, -20, 2), 0.1)


def test_play_spends_on_losses_only_and_tops_up_in_extras():
    o = pd.DataFrame({"game_pk": 1, "home": True, "inning": [1, 2, 3, 4, 10, 10, 11], "p": 0.9,
                      "flip": [True, False, False, True, False, True, True], "s_runs": 1.0, "s_wins": 0.1})
    pg, went, held, left = play(o, np.stack([np.full(7, 9.0), np.full(7, 0.5), np.full(7, 0.5)]), 2)
    # wins, loses, loses; none for the 4th; one back in the 10th, lost; none; one back in the 11th
    assert went.tolist() == [True, True, True, False, True, False, True]
    assert held.tolist() == [2, 2, 1, 0, 1, 0, 1]
    assert pg.runs.iloc[0] == 2 and pg.challenges.iloc[0] == 5 and left.tolist() == [2, 1]
