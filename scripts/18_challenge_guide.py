"""Every number in docs/draft_challenge_guide.md: when to challenge, by situation.

Usage: python scripts/18_challenge_guide.py [--label mlb_2026]
Needs the pitch table and judgment prior (run_pipeline.sh). Prints each table and writes
guide_*.csv to data/processed/:
  guide_card.csv         how sure to be by spot, inning band and challenges held (2 and 3 to start)
  guide_rules.csv        simulated rules at each noise level, with the noise that matches real players
  guide_shares.csv       wrong calls challenged with one in hand, real teams against the policy
  guide_teams.csv        what teams did in 2026, by side and spot
  guide_score.csv        value of a call and the bar, by score margin
  guide_situations.csv   the worked examples
"Simulated" means model eyes: league-average Gaussian noise and honest confidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abs_judgment.config import COLLEGE_TOKENS_PER_GAME, PROCESSED, TOKENS_PER_GAME  # noqa: E402
from abs_judgment.guide import (  # noqa: E402
    NEAR_EDGE_IN, attach, bars, believe, kept, kept_value, opportunities, play, spot, stake_arrays,
)
from abs_judgment.winvalue import DMAX, STATES, CallValue  # noqa: E402

BANDS, BAND_NAMES = [0, 3, 6, 8, 99], ["1-3", "4-6", "7-8", "9+"]
SPOTS = ["big", "medium", "small"]
NOISE = (2.35, 1.8)  # beside the league estimate, which is an upper bound
CLOSE = 3            # the card is read off games within this many runs


def band(inning: pd.Series) -> pd.Series:
    return pd.cut(inning, BANDS, labels=BAND_NAMES).astype(str)


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(x[i][np.searchsorted(c, c[-1] / 2)])


def check_model(pt: pd.DataFrame, m: CallValue) -> None:
    d = pt[(pt.balls_before <= 3) & (pt.strikes_before <= 2) & (pt.inning <= 9)].sample(20000, random_state=1)
    h = (d.inning - 1) * 2 + (d.half == "bottom")
    w = np.array([m.batting_win(*t) for t in zip(h, (d.bat_score - d.fld_score).clip(-DMAX, DMAX).astype(int), d.balls_before,
                                                 d.strikes_before, d.outs_before, d.base_state)])
    print(f"win model against Statcast's, 20,000 pitches: correlation {np.corrcoef(w, d.bat_win_exp)[0, 1]:.4f}, "
          f"mean absolute gap {np.abs(w - d.bat_win_exp).mean():.4f}")


def card_table(o: pd.DataFrame, bar: np.ndarray) -> dict[int, pd.DataFrame]:
    """The card: median bar in close games, to the nearest 5 points and never under 5."""
    c = (o.lead.abs() <= CLOSE).to_numpy()
    out = {}
    for k in range(1, len(bar)):
        t = pd.Series(bar[k][c]).groupby([o.spot[c].to_numpy(), o.band[c].to_numpy()]).median().unstack()
        out[k] = ((t.loc[SPOTS, BAND_NAMES] * 20).round() / 20).clip(lower=0.05)
    return out


def card_bars(o: pd.DataFrame, card: dict[int, pd.DataFrame]) -> np.ndarray:
    rows, cols = pd.Categorical(o.spot, SPOTS).codes, pd.Categorical(o.band, BAND_NAMES).codes
    return np.stack([np.full(len(o), 9.0)] + [card[k].to_numpy()[rows, cols] for k in sorted(card)])


def copy_teams(o: pd.DataFrame) -> float:
    """Win rate of model eyes that challenge as often as teams did, by spot, inning band, side and
    challenges held, picking the pitches that look most wrong to them."""
    x = o[o.tokens >= 1]
    g = [x.spot, x.band, x.bat, x.tokens.clip(upper=2)]
    want = x.chal.groupby(g).transform("sum")
    go = x.p.groupby(g).rank(ascending=False, method="first") <= want
    return float(x.flip[go].mean())


def per_season(x: pd.Series, games: int) -> float:
    return float(x.sum() / (2 * games) * 162)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="mlb_2026")
    a = ap.parse_args()
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
    pt = pd.read_parquet(PROCESSED / f"pitch_table_{a.label}.parquet")
    sigma = 1.7 / json.load(open(PROCESSED / f"judgment_prior_{a.label}.json"))["mean"][1]
    halves = len(pt.drop_duplicates(["game_pk", "inning", "half"]))
    games = pt.game_pk.nunique()
    m = CallValue(pt)
    check_model(pt, m)
    runs, wins = stake_arrays(m)
    base = attach(opportunities(pt), runs, wins)
    base["spot"], base["band"] = spot(base.balls_before, base.strikes_before, base.base_state), band(base.inning)
    print(f"{len(base):,} calls within {NEAR_EDGE_IN:g} in of the edge, average worth {base.s_runs.mean():.3f} runs; noise {sigma:.2f} in")

    # ---- the policy and the card -------------------------------------------------
    o = believe(base, sigma, 0)
    V = {(u, k): kept_value(m, o, halves, runs, wins, k, u) for u, k in
         (("wins", TOKENS_PER_GAME), ("runs", TOKENS_PER_GAME), ("wins", COLLEGE_TOKENS_PER_GAME))}
    bar = {key: bars(o, v, key[0]) for key, v in V.items()}
    card = card_table(o, bar["wins", 3])  # with one or two left the college rule prices them as MLB's does
    rows = [{"held": k, "spot": s, **card[k].loc[s].to_dict()} for k in card for s in SPOTS]
    pd.DataFrame(rows).to_csv(PROCESSED / "guide_card.csv", index=False)
    print("\nthe card: how sure to be\n" + pd.DataFrame(rows).to_string(index=False))
    two = {k: card[k] for k in (1, 2)}
    exact, simple, c = bar["wins", 2][1], card_bars(o, two)[1], (o.lead.abs() <= CLOSE).to_numpy()
    print(f"last challenge, close games: exact bar more than 15 points from the card on {(np.abs(exact - simple) > 0.15)[c].mean():.3f} of calls")
    e = c & (o.outs_before == 2).to_numpy() & (o.base_state == 0).to_numpy() & (o.inning <= 3).to_numpy()
    print("  two outs, nobody on, innings 1-3, last challenge, by count: "
          + ", ".join(f"{x} {v:.0%}" for x, v in pd.Series(exact[e]).groupby((o.balls_before.astype(str) + "-" + o.strikes_before.astype(str))[e].to_numpy()).median().items()))

    # ---- rules, and the noise that fits real players --------------------------------
    chal = base[base.chal]
    real = {"wins": per_season(chal.s_wins[chal.flip], games), "runs": per_season(chal.s_runs[chal.flip], games),
            "challenges": len(chal) / (2 * games), "overturned": chal.flip.mean()}
    out, shares = [{"noise_in": np.nan, "rule": "real teams", "start": 2, **real}], []
    inhand = base[base.tokens >= 1]
    groups = {"all": lambda d: d.flip, "big": lambda d: d.flip & (d.spot == "big"), "medium": lambda d: d.flip & (d.spot == "medium"),
              "small": lambda d: d.flip & (d.spot == "small"), "9th on": lambda d: d.flip & (d.inning >= 9)}
    shares.append({"who": "real teams", **{n: inhand.chal[f(inhand)].mean() for n, f in groups.items()}})
    fit = {}
    for sg in (sigma,) + NOISE:
        q = o if sg == sigma else believe(base, sg, 0)
        fit[sg] = copy_teams(q)
        vq = {k: V["wins", k] if sg == sigma else kept_value(m, q, halves, runs, wins, k, "wins") for k in (2, 3)}
        bq = {k: bars(q, vq[k], "wins") for k in (2, 3)}
        rules = [("full policy", 2, bq[2]), ("card", 2, card_bars(q, two)), ("full policy", 3, bq[3]), ("card", 3, card_bars(q, card))]
        if sg == sigma:
            rules.insert(1, ("full policy, priced in runs", 2, bar["runs", 2]))
        pg = {}
        for name, start, b in rules:
            g, went, held, left = play(q, b, start)
            pg[name, start] = g
            out.append({"noise_in": sg, "rule": name, "start": start, "wins": per_season(g.wins, games), "runs": per_season(g.runs, games),
                        "challenges": g.challenges.sum() / (2 * games), "overturned": g.overturned.sum() / g.challenges.sum()})
            if (name, start) == ("full policy", 2):
                d = q.assign(went=went)[held >= 1]
                shares.append({"who": f"policy, {sg:.2f} in", **{n: d.went[f(d)].mean() for n, f in groups.items()}})
                late = went & (q.inning >= 9).to_numpy() & (q.spot == "medium").to_numpy()
                print(f"noise {sg:.2f}: policy ends with both {(left == 2).mean():.3f}; wins {q.flip[late].mean():.3f} of medium spots from the 9th")
        if sg == sigma:
            d = (pg["full policy", 2].wins - pg["full policy, priced in runs", 2].wins) / 2 * 162
            print(f"  pricing in wins instead of runs: {d.mean():+.3f} +/- {d.std() / np.sqrt(len(d)):.3f} wins per team-season")
    out, shares = pd.DataFrame(out), pd.DataFrame(shares)
    print("\nwin rate of model eyes copying teams' challenge rates: " + ", ".join(f"{k:.2f} in {v:.3f}" for k, v in fit.items())
          + f"; real {real['overturned']:.3f}")
    out.to_csv(PROCESSED / "guide_rules.csv", index=False); shares.to_csv(PROCESSED / "guide_shares.csv", index=False)
    print("\nrules, per team-season (wins and runs are gross: only this team's own overturned calls)\n" + out.round(3).to_string(index=False))
    print("\nshare of wrong calls challenged with a challenge in hand\n" + shares.round(3).to_string(index=False))

    # ---- what teams did ---------------------------------------------------------
    b2 = bar["wins", 2]
    x = inhand.assign(need_wins=np.where(inhand.tokens >= 2, b2[2][inhand.index], b2[1][inhand.index]),
                      lost_wins=kept(V["wins", 2], inhand.home.to_numpy(int), inhand.h.to_numpy(), inhand.lead.to_numpy(), inhand.tokens.clip(1, 2).to_numpy()),
                      side=np.where(inhand.bat, "hitters", "battery"))
    w, ch = x[x.flip], x[x.chal]
    g = ["side", "spot"]
    t = pd.DataFrame({"wrong_calls": w.groupby(g).size(), "challenged": w.groupby(g).chal.mean(), "won": ch.groupby(g).flip.mean(),
                      "challenges": ch.groupby(g).size(), "runs_left": w[~w.chal].groupby(g).s_runs.sum() / (2 * games) * 162}).reset_index()
    t.to_csv(PROCESSED / "guide_teams.csv", index=False)
    print("\nwhat teams did, challenge in hand\n" + t.round(3).to_string(index=False))
    hi = ch[ch.need_wins >= 0.65]
    print(f"challenges where 65% or more was needed: {len(hi)}, won {hi.flip.mean():.3f}, needed {hi.need_wins.mean():.3f}, "
          f"net {per_season(np.where(hi.flip, hi.s_wins, -hi.lost_wins), games):+.3f} wins per team-season")
    late = ch[(ch.inning >= 9) & (ch.spot == "medium")]
    print(f"medium spots from the 9th: {len(late)} challenges, won {late.flip.mean():.3f}, average bar {late.need_wins.mean():.3f}")
    zero = base[(base.tokens == 0) & base.flip]
    print(f"wrong calls with none left: {len(zero) / base.flip.sum():.3f} of all, {per_season(zero.s_runs, games):.1f} runs per team-season")
    cnt = w[w.bat].groupby(["balls_before", "strikes_before"]).chal.mean()
    print(f"hitters on wrong strikes: 3-0 {cnt[3, 0]:.3f}, 3-2 {cnt[3, 2]:.3f}")
    gs = pd.read_csv(PROCESSED / f"game_summaries_{a.label}.csv")
    left = pd.concat([gs.sim_home_remaining_ruleA, gs.sim_away_remaining_ruleA]).to_numpy()
    used = pd.concat([gs.extracted_home, gs.extracted_away]).to_numpy()
    print(f"team-games ending with both: {(left == 2).mean():.3f}; never challenged {(used == 0).mean():.3f}; challenged and won all {((left == 2) & (used > 0)).mean():.3f}")
    n9 = inhand[inhand.inning >= 9].assign(team=lambda d: np.where(d.home, d.home_id, d.away_id))
    ts = n9.assign(hit=n9.chal & n9.flip).groupby(["team", "bat"]).agg(rate=("chal", "mean"), hits=("hit", "mean"))
    ts = ts - ts.groupby("bat").transform("mean")
    slope = (ts.rate * ts.hits).sum() / (ts.rate ** 2).sum()
    res = ts.hits - slope * ts.rate
    print(f"from the 9th, {len(ts)} team-sides: extra challenges won {slope:.3f} +/- {np.sqrt((res ** 2).sum() / (len(ts) - 3) / (ts.rate ** 2).sum()):.3f}; "
          f"average bar {np.average(x.need_wins[(x.inning >= 9) & x.chal]):.3f}")
    allc = pt[pt.challenged & pt.abs_edge_in.notna()]
    far = allc[allc.abs_edge_in.abs() > NEAR_EDGE_IN]
    print(f"challenges beyond {NEAR_EDGE_IN:g} in, left out above: {len(far)}, won {int(far.challenge_overturned.astype(bool).sum())}")

    # ---- score margin ------------------------------------------------------------
    mix = base.groupby(["spot", "bat", "state"]).size().rename("n").reset_index()
    rows = []
    for lead in range(-5, 6):
        for name, inns in zip(["1-3", "4-6", "7-8", "9"], [(1, 2, 3), (4, 5, 6), (7, 8), (9,)]):
            for sp in SPOTS + ["all"]:
                part = mix if sp == "all" else mix[mix.spot == sp]
                need, worth, wt = {1: [], 2: []}, [], []
                for h in (2 * (i - 1) + j for i in inns for j in (0, 1)):
                    for bat in (True, False):
                        home = int((h % 2 == 1) == bat)
                        if h == 17 and (lead if home else -lead) > 0:
                            continue  # the home team leads: no bottom of the 9th
                        d = part[part.bat == bat]
                        s = wins[h, (lead if bat else -lead) + DMAX, d.state.to_numpy()]
                        worth.append(s); wt.append(d.n.to_numpy())
                        for k in (1, 2):
                            v = float(kept(V["wins", 2], home, h, lead, k))
                            need[k].append(v / (v + s))
                wt = np.concatenate(wt)
                rows.append({"lead": lead, "innings": name, "spot": sp, "points": 100 * np.average(np.concatenate(worth), weights=wt),
                             **{f"bar_{k}": 100 * wmedian(np.concatenate(need[k]), wt) for k in (1, 2)}})
    sc = pd.DataFrame(rows); sc.to_csv(PROCESSED / "guide_score.csv", index=False)
    for v in ("points", "bar_1", "bar_2"):
        print(f"\nby own lead: {v}\n" + sc.pivot_table(index=["spot", "lead"], columns="innings", values=v).round(1).to_string())
    left_wins = w[~w.chal].groupby(w.lead.abs().clip(upper=6)).s_wins.sum()
    print("\nshare of win value left unchallenged by margin (6 = six or more): " + ", ".join(f"{i} {v:.3f}" for i, v in (left_wins / left_wins.sum()).items()))
    tie = np.where(w.lead == 0, "tied", np.where(w.lead.abs() == 1, "one run", "wider"))
    byinn = w.chal.groupby([w.band, tie]).mean().unstack()
    byinn["n_tied"] = pd.Series(tie == "tied", index=w.index).groupby(w.band).sum()
    byinn["won_tied"] = ch.flip[ch.lead == 0].groupby(ch.band).mean()
    byinn["won_one_run"] = ch.flip[ch.lead.abs() == 1].groupby(ch.band).mean()
    print("\nwrong calls challenged, by inning and margin\n" + byinn.round(3).to_string())

    # ---- worked situations -----------------------------------------------------------
    sits = [("Top 1, tied, nobody on, 0-0", 1, "top", 0, (0, 0, 0, 0), True), ("Top 3, home team up 1, loaded, two out, 3-2", 3, "top", 1, (3, 2, 2, 7), False),
            ("Top 4, tied, leadoff hitter, 3-0", 4, "top", 0, (3, 0, 0, 0), True), ("Top 4, tied, nobody on, two out, 3-0", 4, "top", 0, (3, 0, 2, 0), True),
            ("Top 9, down 1, leadoff hitter, 0-0", 9, "top", -1, (0, 0, 0, 0), True), ("Bottom 9, tied, runner on third, one out, 2-2", 9, "bottom", 0, (2, 2, 1, 4), True),
            ("Top 7, up 6, nobody on, one out, 3-0", 7, "top", 6, (3, 0, 1, 0), True)]
    rows = []
    for name, inn, half, lead, st, bat in sits:
        h, i = 2 * (inn - 1) + (half == "bottom"), STATES.index(st)
        home, s = int((half == "bottom") == bat), wins[2 * (inn - 1) + (half == "bottom"), (lead if bat else -lead) + DMAX, STATES.index(st)]
        r = {"situation": name, "runs": runs[i], "points": 100 * s}
        for k in (2, 1):
            v, vr = float(kept(V["wins", 2], home, h, lead, k)), float(kept(V["runs", 2], home, h, lead, k))
            r[f"bar_{k}_left"], r[f"bar_{k}_left_in_runs"] = 100 * v / (v + s), 100 * vr / (vr + runs[i])
        rows.append(r)
    rows = pd.DataFrame(rows); rows.to_csv(PROCESSED / "guide_situations.csv", index=False)
    print("\nworked situations\n" + rows.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
