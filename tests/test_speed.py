"""The fast versions give the slow versions' answers."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from abs_judgment.models import bootstrap_judgment
from abs_judgment.policy import ExpectedGain


def test_expected_gain_matches_a_pass_over_every_pitch():
    rng = np.random.default_rng(3)
    p, s, w = rng.beta(1, 4, 5000), rng.gamma(2, 0.08, 5000), rng.random(5000)
    p[:3] = [0.0, 1.0, 0.5]
    w /= w.sum()
    even, weighted = ExpectedGain(p, s), ExpectedGain(p, s, w)
    for d in (0.0, 0.01, 0.08, 0.2, 1.0, 50.0):
        each = np.maximum(0, p * s - (1 - p) * d)
        assert np.isclose(even(d), each.mean(), atol=1e-13) and np.isclose(weighted(d), (w * each).sum(), atol=1e-13)


def test_bootstrap_matches_refitting_the_formula():
    rng = np.random.default_rng(5)
    n = 60
    d = pd.DataFrame({"judgment_z": rng.normal(size=n), "x": rng.normal(size=n), "q": rng.integers(0, 5, n),
                      "side": np.where(rng.random(n) < 0.05, "S", "R"), "w": rng.integers(50, 300, n)})
    d["y"] = 0.3 * d.judgment_z - 0.2 * d.x + 0.1 * d.q + rng.normal(size=n)
    d.loc[4, "x"] = np.nan  # a row the model drops
    f = "y ~ judgment_z + C(q) + x + C(side)"  # a rare level, so some draws lack it
    fast = bootstrap_judgment(smf.wls(f, data=d, weights=d.w).fit(), n, draws=60)
    rng = np.random.default_rng(0)
    for b in range(60):
        dd = d.iloc[rng.integers(0, n, n)].dropna()
        assert np.isclose(fast[b], smf.wls(f, data=dd, weights=dd.w).fit().params["judgment_z"], atol=1e-10)
