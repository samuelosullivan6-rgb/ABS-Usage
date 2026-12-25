"""What an ABS challenge system would have meant in ACC games, and the challenges the
conference does have (replay).

Usage: python scripts/16_acc_analysis.py [--draws 300] [--seed 0]
Needs the ACC tables (15_acc_pull.py) and the MLB 2026 pitch table, stakes and judgment
prior (run_pipeline.sh 2026). Outputs (data/processed/):
  acc_calls.csv           wrong calls by the ABS box: ACC against MLB 2026
  acc_ump_zone.csv        called-strike share just outside the box, by side
  acc_plate_edges.csv     where the called zone ends on each side of the plate (tracking check)
  acc_tracking_check.csv  the 2026 count if every pitch were tracked an inch or two off
  acc_height_check.csv    the same counts if every listed height is off by an inch
  acc_games_2026.csv      2026 tournament, game by game
  acc_simulation.csv      challenges, overturns and runs at 2, 3 and 5 challenges per team
  acc_token_value.csv     what each held challenge is worth, by inning (college rule)
  acc_reviews_summary.csv replay reviews by season and reason
  d2_abs_summary.csv      real Division II challenges, by season and side

Two simulations. "mlb_behavior" has ACC teams challenge at the rate MLB teams did in 2026 on
pitches of the same side, distance, direction and strike count with a challenge in hand.
"dynamic" is the policy of 06_policy.py: MLB's league perceptual noise, a calibrated belief fit
on the ACC pitches, and the token priced by backward induction. Run values are MLB 2026 stakes
by count, outs and bases (winvalue.CallValue).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abs_judgment.college import ACC_TEAMS, add_calls, add_geometry  # noqa: E402
from abs_judgment.config import COLLEGE_TOKENS_PER_GAME, PROCESSED  # noqa: E402
from abs_judgment.judgment import miss_direction  # noqa: E402
from abs_judgment.zone import edge_distance_in_np  # noqa: E402
from abs_judgment.policy import (  # noqa: E402
    attach_stakes, extras_value, fit_logit_1d, simulate_policy, subjective_p, token_value_dp, token_value_table,
)

NEAR_EDGE_IN = 3.0
LOGIT_TO_PROBIT = 1.7
START_TOKENS = (2, COLLEGE_TOKENS_PER_GAME, 5)
EDGE_BINS = np.r_[-np.inf, np.arange(-4, 6.5, 1.0), np.inf]
MIN_CELL = 50
MLB_COLS = ["game_pk", "inning", "half", "is_take", "orig_called_strike", "orig_called_ball", "abs_edge_in", "mid_x", "mid_z",
            "sz_top", "sz_bot", "strikes_before", "batter_challenged", "fielder_challenged", "bat_tokens_before_ruleB",
            "fld_tokens_before_ruleB"]


def load_mlb() -> pd.DataFrame:
    m = pd.read_parquet(PROCESSED / "pitch_table_mlb_2026.parquet", columns=MLB_COLS)
    st, bl = m.orig_called_strike.astype(bool), m.orig_called_ball.astype(bool)
    m = m[(st | bl) & m.is_take.astype(bool) & m.abs_edge_in.notna()].copy()
    st = m.orig_called_strike.astype(bool)
    m["side"] = np.where(st, "bat", "fld")
    m["e_signed"] = np.where(st, m.abs_edge_in, -m.abs_edge_in)
    m["wrong_strike"], m["wrong_ball"] = st & (m.abs_edge_in > 0), ~st & (m.abs_edge_in <= 0)
    m["direction"] = miss_direction(m.mid_x, m.mid_z, m.sz_top, m.sz_bot)
    m["in_hand"] = np.where(st, m.bat_tokens_before_ruleB, m.fld_tokens_before_ruleB) >= 1
    m["chal"] = np.where(st, m.batter_challenged, m.fielder_challenged).astype(bool)
    return m


def call_row(name: str, d: pd.DataFrame) -> dict:
    n = d.game_pk.nunique()
    per_game = d.groupby("game_pk")[["wrong_strike", "wrong_ball"]].sum()
    tot = per_game.sum(axis=1) / 2
    near = d[d.abs_edge_in.abs() <= NEAR_EDGE_IN]
    return {"sample": name, "games": n, "calls": len(d), "calls_per_team_game": len(d) / (2 * n),
            "wrong_strikes": int(d.wrong_strike.sum()), "wrong_balls": int(d.wrong_ball.sum()),
            "wrong_strikes_per_team_game": per_game.wrong_strike.mean() / 2, "wrong_balls_per_team_game": per_game.wrong_ball.mean() / 2,
            "wrong_per_team_game": tot.mean(), "wrong_per_team_game_se": tot.std(ddof=1) / np.sqrt(n),
            "share_calls_wrong": (d.wrong_strike | d.wrong_ball).mean(),
            "share_near_calls_wrong": (near.wrong_strike | near.wrong_ball).mean()}


def ump_zone(name: str, d: pd.DataFrame) -> list[dict]:
    out = []
    for k in ("above", "below", "side"):
        for band, lo, hi in (("0-1 in outside", 0, 1), ("1-2 in outside", 1, 2), ("0-1 in inside", -1, 0)):
            x = d[(d.direction == k) & (d.abs_edge_in > lo) & (d.abs_edge_in <= hi)]
            p = x.side.eq("bat").mean()
            out.append({"sample": name, "direction": k, "band": band, "takes": len(x), "called_strike_share": p,
                        "se": np.sqrt(p * (1 - p) / len(x)) if len(x) else np.nan})
    return out


def plate_edge(d: pd.DataFrame, sign: int) -> float:
    """Inches from the center of the plate where a pitch at mid-height is a strike half the time,
    on one side (sign -1 left, +1 right from the umpire's view). ABS: 8.5 + 1.45 = 9.95."""
    x = d.mid_x.to_numpy(float) * sign * 12
    ok = (x > 4) & (x < 16) & (d.mid_z > d.sz_bot + 0.25).to_numpy() & (d.mid_z < d.sz_top - 0.25).to_numpy()
    a, b = fit_logit_1d(x[ok], d.side.eq("bat").to_numpy(float)[ok])
    return -a / b


def behavior_rates(m: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """MLB 2026 challenge rate with a challenge in hand, by side, edge bin, direction and two strikes;
    and the coarser side-by-bin rate used for cells under MIN_CELL pitches."""
    x = m[m.in_hand].assign(b=lambda d: pd.cut(d.e_signed, EDGE_BINS, labels=False), k2=lambda d: d.strikes_before == 2)
    fine = x.groupby(["side", "b", "direction", "k2"]).chal.agg(["mean", "size"])
    return fine[fine["size"] >= MIN_CELL]["mean"], x.groupby(["side", "b"]).chal.mean()


def simulate_behavior(o: pd.DataFrame, rate: np.ndarray, start: int, draws: int, rng: np.random.Generator) -> pd.DataFrame:
    """Play each game `draws` times, challenging at `rate`. One row per draw and game (both teams)."""
    gk, home, team = o.game_pk.to_numpy(), o.home_id.to_numpy(), o.team.to_numpy()
    inn, flip, stake = o.inning.to_numpy(), o.true_flip.to_numpy(bool), o.stake.to_numpy(float)
    cand = np.flatnonzero(rate > 0)
    rows = []
    for d in range(draws):
        go = cand[rng.random(len(cand)) < rate[cand]]
        game, last, tok, acc = None, 0, {}, None
        for i in go:
            if gk[i] != game:
                game, last, tok = gk[i], 0, {}
                acc = {"draw": d, "game_pk": game, "runs": 0.0, "challenges": 0, "overturned": 0}
                rows.append(acc)
            is_home = team[i] == home[i]
            if inn[i] >= 10 and inn[i] != last:
                # this inning's top-up; earlier extra innings without a challenge change nothing
                last = inn[i]
                tok = {s: max(tok.get(s, start), 1) for s in (True, False)}
            k = tok.get(is_home, start)
            if k == 0:
                continue
            acc["challenges"] += 1
            if flip[i]:
                acc["overturned"] += 1
                acc["runs"] += stake[i]
            else:
                tok[is_home] = k - 1
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--policy-draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

    pt = pd.read_parquet(PROCESSED / "acc_pitches.parquet")
    G = pd.read_csv(PROCESSED / "acc_games.csv")
    st = pd.read_csv(PROCESSED / "stakes_mlb_2026.csv")
    pt["stake"] = np.abs(attach_stakes(pt, st))
    called = pt[pt.called].sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).copy()
    called["true_flip"] = called.miss
    t26 = called[(called.season == 2026) & called.tournament]
    mlb = load_mlb()

    # ---- wrong calls by the ABS box -------------------------------------------
    samples = [("ACC tournament 2026", t26)] + [(f"ACC {y}", d) for y, d in called.groupby("season")] + [("ACC 2022-26", called), ("MLB 2026", mlb)]
    calls = pd.DataFrame([call_row(n, d) for n, d in samples])
    stake_left = called.assign(r=np.where(called.miss, called.stake, 0.0))
    calls["runs_per_team_game"] = [stake_left.loc[d.index, "r"].sum() / (2 * d.game_pk.nunique()) if n != "MLB 2026" else np.nan for n, d in samples]
    calls.to_csv(PROCESSED / "acc_calls.csv", index=False)
    print(calls.round(3).to_string(index=False))

    zone = pd.DataFrame(ump_zone("ACC tournament 2026", t26) + ump_zone("ACC 2022-26", called) + ump_zone("MLB 2026", mlb))
    zone.to_csv(PROCESSED / "acc_ump_zone.csv", index=False)
    print("\ncalled-strike share by side of the box\n" + zone.pivot(index=["band", "direction"], columns="sample", values=["called_strike_share", "takes"]).round(3).to_string())

    # A tracking offset would widen one side of the plate and narrow the other; a wide zone widens both.
    called["venue"] = called.game_pk.map(G.set_index("game_pk").venue)
    groups = [("MLB 2026", mlb)] + [(f"ACC {v} {y}", d) for (v, y), d in called.groupby(["venue", "season"]) if len(d) > 1000]
    edges = pd.DataFrame([{"sample": n, "left_in": plate_edge(d, -1), "right_in": plate_edge(d, 1)} for n, d in groups])
    edges.to_csv(PROCESSED / "acc_plate_edges.csv", index=False)
    print("\nwhere the called zone ends, inches from the center of the plate (ABS 9.95)\n" + edges.round(2).to_string(index=False))

    # ---- how much the listed heights matter -----------------------------------
    hs = []
    for off in (-1.0, 0.0, 1.0):
        q = pt.drop(columns=["feed_sz_top", "feed_sz_bot"]).assign(batter_height_in=pt.batter_height_in + off)
        q = add_calls(add_geometry(q))
        for n, d in (("ACC tournament 2026", q[(q.season == 2026) & q.tournament]), ("ACC 2022-26", q)):
            d = d[d.called]
            hs.append({"height_error_in": off, **{k: v for k, v in call_row(n, d).items() if k in ("sample", "wrong_strikes", "wrong_balls", "wrong_per_team_game")}})
    hs = pd.DataFrame(hs); hs.to_csv(PROCESSED / "acc_height_check.csv", index=False)
    print("\nif listed heights are off\n" + hs.round(3).to_string(index=False))

    # ---- how much a tracking offset would matter ---------------------------------
    tc = []
    for dx, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (0, -2), (0, 2)):
        e = edge_distance_in_np(t26.mid_x.to_numpy() + dx / 12, t26.mid_z.to_numpy() + dz / 12, t26.sz_top.to_numpy(), t26.sz_bot.to_numpy())
        tc.append({"shift_x_in": dx, "shift_z_in": dz, "wrong_calls": int(np.where(t26.side == "bat", e > 0, e <= 0).sum())})
    tc = pd.DataFrame(tc); tc.to_csv(PROCESSED / "acc_tracking_check.csv", index=False)
    print("\n2026 wrong calls if tracking were offset\n" + tc.to_string(index=False))
    per_call, calls_tg = calls.set_index("sample").share_calls_wrong, calls.set_index("sample").calls_per_team_game
    ha, hm = per_call["ACC tournament 2026"], per_call["MLB 2026"]
    dn = calls_tg["ACC tournament 2026"] - calls_tg["MLB 2026"]
    print(f"gap in wrong calls per team-game {ha * calls_tg['ACC tournament 2026'] - hm * calls_tg['MLB 2026']:.2f}, "
          f"of which more called pitches: {hm * dn:.2f} (at MLB's rate) to {ha * dn:.2f} (at the ACC's)")

    # ---- 2026 tournament by game ----------------------------------------------
    rows = []
    for g in G[(G.season == 2026) & G.tournament].itertuples():
        d = t26[(t26.game_pk == g.game_pk) & t26.miss]
        r = {"game_date": g.game_date, "away": g.away, "home": g.home, "score": f"{g.away_runs}-{g.home_runs}", "wrong_calls": len(d)}
        for s, tid in (("away", g.away_id), ("home", g.home_id)):
            r[f"against_{s}"] = int((d.team == tid).sum())
            r[f"runs_against_{s}"] = d.loc[d.team == tid, "stake"].sum()
        top = d.loc[d.stake.idxmax()]
        r["costliest"] = (f"{top.half} {top.inning}, {top.balls_before}-{top.strikes_before}, {'strike' if top.side == 'bat' else 'ball'} to {top.batter_name}, "
                          f"{abs(top.abs_edge_in):.1f} in {'outside' if top.side == 'bat' else 'inside'}, against {ACC_TEAMS[int(top.team)]}")
        r["costliest_runs"] = top.stake
        rows.append(r)
    byg = pd.DataFrame(rows); byg.to_csv(PROCESSED / "acc_games_2026.csv", index=False)
    print("\n2026 tournament by game\n" + byg.round(2).to_string(index=False))

    # ---- simulations ------------------------------------------------------------
    fine, coarse = behavior_rates(mlb)
    b = pd.cut(called.e_signed, EDGE_BINS, labels=False)
    key = list(zip(called.side, b, called.direction, called.strikes_before == 2))
    rate = np.array([fine.get(k, coarse.get(k[:2], 0.0)) for k in key])
    prior = json.load(open(PROCESSED / "judgment_prior_mlb_2026.json"))
    sigma = LOGIT_TO_PROBIT / prior["mean"][1]
    opp = called[called.e_signed.abs() <= NEAR_EDGE_IN]
    n_half = len(pt.drop_duplicates(["game_pk", "inning", "half"]))
    lam = len(opp) / (2 * n_half)
    last = pt.groupby("game_pk").inning.max(); nx = int((last >= 10).sum()); xi = int((last[last >= 10] - 9).sum())
    p_x, rho = nx / len(last), (xi - nx) / xi if xi else 0.0
    print(f"\nACC opportunities {len(opp):,}, {lam:.3f} per team-half-inning; extras {nx} of {len(last)} games; noise {sigma:.2f} in; "
          f"umpire wrong on {opp.true_flip.mean():.3f}")
    sims, tv = [], []
    n_tg = {"ACC tournament 2026": 2 * t26.game_pk.nunique(), "ACC 2022-26": 2 * called.game_pk.nunique()}
    in26 = set(t26.game_pk)

    def record(model: str, k: int, pg: pd.DataFrame, draws: int) -> None:
        for n, x, wrong in (("ACC tournament 2026", pg[pg.game_pk.isin(in26)], t26.miss.sum()), ("ACC 2022-26", pg, called.miss.sum())):
            s = x.groupby("draw")[["runs", "challenges", "overturned"]].sum().reindex(range(draws), fill_value=0)
            sims.append({"sample": n, "model": model, "start_tokens": k, "challenges_per_team_game": s.challenges.mean() / n_tg[n],
                         "overturn_rate": s.overturned.sum() / s.challenges.sum(), "overturned_total": s.overturned.mean(),
                         "overturned_lo": s.overturned.quantile(0.05), "overturned_hi": s.overturned.quantile(0.95),
                         "share_of_wrong_calls_fixed": s.overturned.mean() / wrong, "runs_per_team_game": s.runs.mean() / n_tg[n]})

    for k in START_TOKENS:
        record("mlb_behavior", k, simulate_behavior(called, rate, k, a.draws, rng), a.draws)
        pgs = []
        for d in range(a.policy_draws):
            e = opp.e_signed.to_numpy() + np.random.default_rng(a.seed + d).normal(0, sigma, len(opp))
            ab = fit_logit_1d(e, opp.true_flip.to_numpy())
            o = opp.assign(p=subjective_p(e, sigma, "calibrated", ab))
            V, _, _ = token_value_dp(o[["p", "stake"]], lam_per_half=lam, k_max=k, p_extras=p_x, rho=rho)
            Vx = extras_value(o[["p", "stake"]], lam, rho, k_max=k)
            pgs.append(simulate_policy(o, "dynamic", V, Vx=Vx, start_tokens=k)["per_game"].assign(draw=d))
            if k == COLLEGE_TOKENS_PER_GAME:
                tv.append(token_value_table(V))
        record("dynamic", k, pd.concat(pgs), a.policy_draws)
    sims = pd.DataFrame(sims); sims.to_csv(PROCESSED / "acc_simulation.csv", index=False)
    print("\nsimulated challenges\n" + sims.round(3).to_string(index=False))
    tv = pd.concat(tv).groupby(["inning", "half", "tokens"]).token_value.agg(["mean", "std"]).reset_index()
    tv.to_csv(PROCESSED / "acc_token_value.csv", index=False)
    print("\nvalue of each held challenge, runs, top of the inning\n" + tv[tv.half == "top"].pivot(index="inning", columns="tokens", values="mean").round(3).to_string())

    # MLB teams under the same replay of rates, as a check on the behavior model
    chk = mlb[mlb.in_hand]
    print(f"\ncheck: MLB 2026 observed {chk.chal.sum() / (2 * mlb.game_pk.nunique()):.2f} challenges per team-game, "
          f"overturned {(chk.chal & (chk.e_signed > 0)).sum() / chk.chal.sum():.3f} by location")

    # ---- the challenges the ACC has: replay -------------------------------------
    R = pd.read_csv(PROCESSED / "acc_reviews.csv")
    R = R[R.tournament]
    tg = G[G.tournament].groupby("season").game_pk.nunique()
    T = R[R.initiated_by == "team"]
    rs = pd.concat([T.groupby("season").overturned.agg(challenges="size", overturned="sum").reset_index().assign(reason="all"),
                    T.groupby(["season", "reason"]).overturned.agg(challenges="size", overturned="sum").reset_index()])
    rs["games"] = rs.season.map(tg); rs["overturn_rate"] = rs.overturned / rs.challenges
    rs.to_csv(PROCESSED / "acc_reviews_summary.csv", index=False)
    print("\nreplay challenges by teams, ACC tournament\n" + rs[rs.reason == "all"].round(3).to_string(index=False))
    al = T.groupby("reason").overturned.agg(["size", "sum"]).sort_values("size", ascending=False)
    print(al.to_string())

    # ---- real college ABS challenges ----------------------------------------------
    C = pd.read_csv(PROCESSED / "d2_abs_challenges.csv"); L = pd.read_csv(PROCESSED / "d2_abs_games.csv")
    gs = L.groupby("season").game_pk.nunique()
    d2 = pd.concat([C.groupby("season").is_overturned.agg(["size", "sum"]).reset_index().assign(side="all"),
                    C.groupby(["season", "challenge_side"]).is_overturned.agg(["size", "sum"]).reset_index().rename(columns={"challenge_side": "side"}),
                    C.groupby("challenge_side").is_overturned.agg(["size", "sum"]).reset_index().rename(columns={"challenge_side": "side"}).assign(season="all"),
                    pd.DataFrame([{"season": "all", "side": "all", "size": len(C), "sum": C.is_overturned.sum()}])])
    d2["games"] = d2.season.map(gs).fillna(len(L)); d2["overturn_rate"] = d2["sum"] / d2["size"]; d2["per_team_game"] = d2["size"] / (2 * d2.games)
    d2.to_csv(PROCESSED / "d2_abs_summary.csv", index=False)
    print("\nDivision II ABS challenges\n" + d2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
