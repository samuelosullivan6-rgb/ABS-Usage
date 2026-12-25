"""Run value and win probability of a called pitch in every situation, for average teams.

Why not Statcast's delta_run_exp: in the 2026 files it varies with the count but hardly with
runners or outs (a bases-loaded walk averages about +0.25 runs though it forces one in), so it
cannot price a call by situation (decision 24).

P(runs in the rest of the half | count, outs, bases) is built in one step from the pitch table:
the count sets the mix of plate-appearance results; the result moves the outs and bases as it
did that season; the rest of the half follows the 24-state run distribution. Innings 1 to 8
only, so walk-offs and the placed runner do not distort it. The mix of
results at a count is pooled over runners and outs, which leaves some states with runners on a few
percent low; it largely cancels in the ball-minus-strike difference. A ball in a three-ball count forces
the runners along; a strike in a two-strike count is an out.

Win probability plays the remaining half-innings forward with the league run distribution. The
home half of the 9th or later ends when the home team leads; extra innings start with a runner
on second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RMAX = 15          # most runs tracked in a half-inning
DMAX = 12          # score differential is clipped at +/- DMAX
N_HALVES = 80      # halves played forward before a tie is called even
RESULT = {"strikeout": "K", "strikeout_double_play": "K", "walk": "BB", "hit_by_pitch": "BB", "single": "1B",
          "double": "2B", "triple": "3B", "home_run": "HR"}
STATES = [(b, s, o, r) for b in range(4) for s in range(3) for o in range(3) for r in range(8)]


def shift(runs: int, dist: np.ndarray) -> np.ndarray:
    """Distribution of runs + X for X ~ dist, with the tail pooled at RMAX."""
    out = np.zeros(RMAX + 1)
    k = min(int(runs), RMAX)
    out[k:] = dist[:RMAX + 1 - k]
    out[RMAX] += dist[RMAX + 1 - k:].sum()
    return out


def walk(bases: int) -> tuple[int, int]:
    """(bases, runs scored) after a walk; bases = 1*first + 2*second + 4*third."""
    if not bases & 1:
        return bases | 1, 0
    if not bases & 2:
        return bases | 2, 0
    return 7, int(bool(bases & 4))


class CallValue:
    """Fit on a pitch table with the Statcast columns events, bat_score, post_bat_score,
    runs_rest_of_inning and base_state."""

    def __init__(self, pt: pd.DataFrame):
        g = pt[(pt.balls_before <= 3) & (pt.strikes_before <= 2) & (pt.outs_before <= 2) & (pt.inning < 9)]
        g = g.sort_values(["game_pk", "at_bat_number", "pitch_number"])
        pa = ["game_pk", "at_bat_number"]
        first = g.drop_duplicates(pa, keep="first")
        last = g.drop_duplicates(pa, keep="last").copy()
        last["result"] = last.events.map(RESULT).fillna("OUT")  # every other result, outs and errors alike
        nxt = last.groupby(["game_pk", "inning", "half"]).at_bat_number.shift(-1)
        idx = pd.MultiIndex.from_arrays([last.game_pk, nxt.fillna(-1).astype(int)])
        after = first.set_index(pa)[["outs_before", "base_state"]].reindex(idx)
        last["o2"] = np.where(nxt.isna(), 3, after.outs_before.to_numpy())
        last["b2"] = np.where(nxt.isna(), 0, after.base_state.to_numpy())
        last["o2"], last["b2"] = last.o2.fillna(3).astype(int), last.b2.fillna(0).astype(int)
        last["runs"] = (last.post_bat_score - last.bat_score).clip(0, 4).astype(int)

        self.rest = np.zeros((4, 8, RMAX + 1))  # [outs, bases]: runs in the rest of the half from the start of a PA
        self.rest[:, :, 0] = 1
        for (o, b), d in first.groupby(["outs_before", "base_state"]):
            self.rest[int(o), int(b)] = np.bincount(d.runs_rest_of_inning.clip(0, RMAX).astype(int), minlength=RMAX + 1) / len(d)
        given = {}
        for key, d in last.groupby(["outs_before", "base_state", "result"]):
            v = np.zeros(RMAX + 1)
            for (o2, b2, r), n in d.groupby(["o2", "b2", "runs"]).size().items():
                v += n * shift(r, self.rest[o2, b2])
            given[key] = v / len(d)
        seen = g.drop_duplicates(pa + ["balls_before", "strikes_before"]).merge(last[pa + ["result"]], on=pa)
        mix = seen.groupby(["balls_before", "strikes_before"]).result.value_counts(normalize=True).unstack().fillna(0)
        self.at = {}
        for b, s, o, r in STATES:
            v = sum(p * given[o, r, k] for k, p in mix.loc[(b, s)].items() if (o, r, k) in given)
            self.at[b, s, o, r] = v / v.sum()
        self.win = self._win()

    def after_call(self, b: int, s: int, o: int, r: int, ball: bool) -> np.ndarray:
        """Distribution of runs in the rest of the half once the pitch is called."""
        if ball:
            if b < 3:
                return self.at[b + 1, s, o, r]
            bases, run = walk(r)
            return shift(run, self.rest[o, bases])
        if s < 2:
            return self.at[b, s + 1, o, r]
        return self.rest[o + 1, r] if o < 2 else self.rest[3, 0]

    def runs(self, b: int, s: int, o: int, r: int) -> float:
        """Runs the batting team gains when the call is a ball instead of a strike."""
        return float(np.arange(RMAX + 1) @ (self.after_call(b, s, o, r, True) - self.after_call(b, s, o, r, False)))

    # ---- win probability ------------------------------------------------------
    def _win(self) -> np.ndarray:
        """[h, lead + DMAX]: home win probability as half h starts (0 = top of the 1st)."""
        lead = np.arange(-DMAX, DMAX + 1)
        W = np.zeros((N_HALVES + 1, len(lead)))
        W[N_HALVES] = np.where(lead > 0, 1.0, np.where(lead < 0, 0.0, 0.5))
        self.win = W
        for h in range(N_HALVES - 1, -1, -1):
            W[h] = [self.home_win(h, x, self.half_runs(h)) for x in lead]
        return W

    def half_runs(self, h: int) -> np.ndarray:
        return self.rest[0, 2] if h >= 18 else self.rest[0, 0]

    def home_win(self, h: int, home_lead: int, dist: np.ndarray) -> float:
        """Home win probability in half h given the distribution of runs left in it."""
        return float(self.home_after(h, home_lead) @ dist)

    def home_after(self, h: int, home_lead: int) -> np.ndarray:
        """Home win probability by the number of runs still to score in half h."""
        home_bats, r = h % 2 == 1, np.arange(RMAX + 1)
        new = home_lead + r if home_bats else home_lead - r
        v = self.win[h + 1][np.clip(new, -DMAX, DMAX) + DMAX]
        if h >= 16 and not home_bats:
            v = np.where(new > 0, 1.0, v)
        if h >= 17 and home_bats:
            v = np.where(new > 0, 1.0, np.where(new < 0, 0.0, v))
        return v

    def batting_win(self, h: int, lead: int, b: int, s: int, o: int, r: int) -> float:
        """Batting team's win probability before a pitch; lead is the batting team's."""
        w = self.home_win(h, lead if h % 2 else -lead, self.at[b, s, o, r])
        return w if h % 2 else 1 - w

    def wins(self, h: int, lead: int, b: int, s: int, o: int, r: int) -> float:
        """Win probability the batting team gains when the call is a ball instead of a strike."""
        hl = lead if h % 2 else -lead
        d = self.home_win(h, hl, self.after_call(b, s, o, r, True)) - self.home_win(h, hl, self.after_call(b, s, o, r, False))
        return d if h % 2 else -d
