"""Challenge policy by situation, in win probability or runs, without pitch location.

The bar for a challenge is D / (D + S): S is what the call is worth (winvalue.CallValue) and D what
the challenge is worth if kept. D comes from backward induction over the half-innings still to
play and the team's lead, with the token rule of policy.py: kept on a win, spent on a loss, and
topped up to one at the start of each extra inning for a team at zero.

Perception is policy.py's: the true edge plus Gaussian noise, and the calibrated belief that the
call flips given the perceived edge. It sets how often good chances come along and so what a kept
challenge is worth. It is not an input to the guide a player uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .policy import ExpectedGain, fit_logit_1d, subjective_p
from .winvalue import DMAX, RMAX, STATES, CallValue

SLOTS = 8          # decision slots per half-inning
HALVES = 28        # half-innings modeled (14 innings)
NEAR_EDGE_IN = 3.0
P_BINS = 16
STATE_ID = {t: i for i, t in enumerate(STATES)}


def opportunities(pt: pd.DataFrame) -> pd.DataFrame:
    """Called pitches within NEAR_EDGE_IN of the edge, seen by the team the call went against."""
    called = pt.orig_called_strike | pt.orig_called_ball
    o = pt[pt.is_take & pt.abs_edge_in.notna() & (pt.abs_edge_in.abs() <= NEAR_EDGE_IN) & called
           & (pt.balls_before <= 3) & (pt.strikes_before <= 2) & (pt.outs_before <= 2)].copy()
    o["bat"] = o.orig_called_strike.astype(bool)
    o["e_signed"] = np.where(o.bat, o.abs_edge_in, -o.abs_edge_in)
    o["flip"] = o.e_signed > 0
    o["home"] = np.where(o.bat, o.half == "bottom", o.half == "top")
    o["h"] = ((o.inning - 1) * 2 + (o.half == "bottom")).astype(int)
    o["lead"] = np.where(o.bat, 1, -1) * (o.bat_score - o.fld_score).clip(-DMAX, DMAX).astype(int)
    o["state"] = [STATE_ID[t] for t in zip(o.balls_before, o.strikes_before, o.outs_before, o.base_state)]
    o["tokens"] = np.where(o.bat, o.bat_tokens_before_ruleB, o.fld_tokens_before_ruleB)
    o["chal"] = np.where(o.bat, o.batter_challenged, o.fielder_challenged).astype(bool)
    return o.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)


def believe(o: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    """Adds p, the calibrated belief that the call flips, for one draw of perceptual noise."""
    e = o.e_signed.to_numpy() + np.random.default_rng(seed).normal(0, sigma, len(o))
    return o.assign(p=subjective_p(e, sigma, "calibrated", fit_logit_1d(e, o.flip.to_numpy())))


def stake_arrays(m: CallValue) -> tuple[np.ndarray, np.ndarray]:
    """(runs[state], wins[half, batting lead + DMAX, state]) gained from flipping a call."""
    runs = np.array([m.runs(*t) for t in STATES])
    gap = np.array([m.after_call(*t, True) - m.after_call(*t, False) for t in STATES])  # [state, runs]
    wins = np.empty((HALVES, 2 * DMAX + 1, len(STATES)))
    for h in range(HALVES):
        for i, lead in enumerate(range(-DMAX, DMAX + 1)):
            wins[h, i] = gap @ m.home_after(h, lead) if h % 2 else -(gap @ m.home_after(h, -lead))
    return runs, np.maximum(wins, 0)


def attach(o: pd.DataFrame, runs: np.ndarray, wins: np.ndarray) -> pd.DataFrame:
    lead = o.lead.clip(-DMAX, DMAX)
    return o.assign(s_runs=runs[o.state], s_wins=wins[np.minimum(o.h, HALVES - 1), np.where(o.bat, lead, -lead) + DMAX, o.state])


def kept_value(m: CallValue, o: pd.DataFrame, half_innings: int, runs: np.ndarray, wins: np.ndarray, k_max: int, unit: str) -> np.ndarray:
    """V[home?, half, own lead + DMAX, slot, tokens]: value of the challenges a team still holds."""
    bins = pd.qcut(o.p, P_BINS, labels=False, duplicates="drop")
    p = o.groupby(bins).p.mean().to_numpy()
    arrive = {}
    for bat in (True, False):
        x = o[o.bat == bat]
        n = np.zeros((len(STATES), len(p)))
        np.add.at(n, (x.state.to_numpy(), bins[x.index].to_numpy()), 1)
        arrive[bat] = n / n.sum(), len(x) / half_innings / SLOTS
    r, same = np.arange(RMAX + 1), {}
    V = np.zeros((2, HALVES + 1, 2 * DMAX + 1, SLOTS + 1, k_max + 1))
    for home in (0, 1):
        for h in range(HALVES - 1, -1, -1):
            bat = (h % 2) == home
            w, q = arrive[bat]
            for i in range(2 * DMAX + 1):
                own = i - DMAX
                new = own + r if bat else own - r
                nxt = V[home, h + 1, np.clip(new, -DMAX, DMAX) + DMAX, 0].copy()
                if h + 1 >= 18 and h % 2 == 1:
                    nxt[:, 0] = nxt[:, 1]  # the top-up on entering an extra inning
                home_lead = new if home else -new
                over = home_lead > 0 if (h >= 16 and h % 2 == 0) else (home_lead != 0 if h >= 17 else np.zeros(len(r), bool))
                nxt[over] = 0
                V[home, h, i, SLOTS] = m.half_runs(h) @ nxt
                s = runs if unit == "runs" else wins[h, i if bat else 2 * DMAX - i]
                if unit == "wins" or bat not in same:
                    same[bat] = ExpectedGain(np.tile(p, len(STATES)), np.repeat(s, len(p)), w.ravel())
                gain = same[bat]
                for t in range(SLOTS - 1, -1, -1):
                    n = V[home, h, i, t + 1]
                    out = n.copy()
                    for k in range(1, k_max + 1):
                        out[k] += q * gain(n[k] - n[k - 1])
                    V[home, h, i, t] = out
    return V


def kept(V: np.ndarray, home, h, lead, k, slot: int = SLOTS // 2) -> np.ndarray:
    """What the k-th challenge is worth if kept, in the middle of half h."""
    k = np.clip(k, 1, V.shape[-1] - 1)
    i = np.clip(lead, -DMAX, DMAX) + DMAX
    h = np.minimum(h, HALVES - 1)
    return V[home, h, i, slot, k] - V[home, h, i, slot, k - 1]


def bars(o: pd.DataFrame, V: np.ndarray, unit: str) -> np.ndarray:
    """[tokens, pitch]: how sure to be before challenging, at each token count."""
    s = o["s_" + unit].to_numpy()
    out = [np.full(len(o), 9.0)]
    for k in range(1, V.shape[-1]):
        d = kept(V, o.home.to_numpy(int), o.h.to_numpy(), o.lead.to_numpy(), k)
        out.append(d / np.maximum(s + d, 1e-9))
    return np.stack(out)


def play(o: pd.DataFrame, bar: np.ndarray, start: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series]:
    """Every game played forward, challenging when p reaches the bar. Returns per-game totals for
    both teams, which pitches were challenged, the tokens held at each, and tokens left by team-game."""
    game, home, inning = o.game_pk.to_numpy(), o.home.to_numpy(int), o.inning.to_numpy()
    p, flip = o.p.to_numpy(), o.flip.to_numpy()
    went, held, left = np.zeros(len(o), bool), np.zeros(len(o), int), []
    cur, tok, last = None, [start, start], 0
    for i in range(len(o)):
        if game[i] != cur:
            if cur is not None:
                left += tok
            cur, tok, last = game[i], [start, start], 0
        if inning[i] >= 10 and inning[i] != last:
            last, tok = inning[i], [max(x, 1) for x in tok]
        k = held[i] = tok[home[i]]
        if k and p[i] >= bar[min(k, len(bar) - 1), i]:
            went[i] = True
            if not flip[i]:
                tok[home[i]] -= 1
    left += tok
    x = o.assign(went=went, won=went & flip)
    per_game = pd.DataFrame({"runs": x.s_runs.where(x.won, 0.0), "wins": x.s_wins.where(x.won, 0.0), "challenges": x.went,
                             "overturned": x.won}).groupby(x.game_pk).sum()
    return per_game, went, held, pd.Series(left)


def spot(balls, strikes, bases) -> np.ndarray:
    """The guide's three sizes of spot."""
    balls, strikes, bases = (np.asarray(v) for v in (balls, strikes, bases))
    scoring = bases >= 2
    big = ((balls == 3) & (strikes == 2)) | (scoring & (strikes == 2)) | (bases == 7)
    small = (balls <= 1) & (strikes <= 1) & ~scoring
    return np.where(big, "big", np.where(small, "small", "medium"))
