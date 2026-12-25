"""Postseason against regular season, batter challenges, with the brief's definitions.

A "miss" is an umpire-called strike the hitter took, that ABS would have called a
ball (edge > 0), while the batting team held a token (per-inning extras rule).
Direction is the side of the box the pitch's centre is on (judgment.miss_direction).

Usage: python scripts/12_postseason_comparison.py
Outputs (data/processed/, all with the _post suffix; regular-season tables are read only):
  postseason_comparison_post.csv      one row per quantity, regular vs postseason, with n and SE
  monthly_trend_post.csv              regular-season challenge and overturn rates by month
  team_rates_post.csv                 share of hitters' misses challenged, by team, both seasons
  direction_post.csv                  challenge rate on misses by direction and distance band, both seasons
  world_series_post.csv               World Series challenges by game, club and initiator
  same_players_post.csv               the same against each hitter's and catcher's own regular season
  same_clubs_post.csv                 overturn rates against the same clubs' regular seasons, by initiator, with a
                                      season-trend check and the clubs' challenges per game
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abs_judgment.config import PROCESSED  # noqa: E402
from abs_judgment.judgment import miss_direction  # noqa: E402

COLS = ["game_pk", "game_date", "half", "home_team", "away_team", "bat_team", "orig_called_strike", "bat_tokens_before_ruleB",
        "abs_edge_in", "batter_challenged", "challenge_overturned", "strikes_before", "balls_before", "inning",
        "bat_score", "fld_score", "mid_x", "mid_z", "sz_top", "sz_bot"]


def se_p(p: float, n: int) -> float:
    return float(np.sqrt(p * (1 - p) / n)) if n else float("nan")


def load(label: str) -> pd.DataFrame:
    pt = pd.read_parquet(PROCESSED / f"pitch_table_{label}.parquet", columns=COLS)
    pt["team"] = np.where(pt.half == "top", pt.away_team, pt.home_team)
    pt["direction"] = miss_direction(pt.mid_x, pt.mid_z, pt.sz_top, pt.sz_bot)
    pt["close"] = (pt.bat_score - pt.fld_score).abs() <= 1
    pt["month"] = pd.to_datetime(pt.game_date).dt.month
    return pt


def misses(pt: pd.DataFrame) -> pd.DataFrame:
    m = pt[(pt.orig_called_strike & (pt.abs_edge_in > 0) & (pt.bat_tokens_before_ruleB >= 1)).fillna(False).astype(bool)].copy()
    m["chal"] = m.batter_challenged.astype(bool)
    return m


def summarize(pt: pd.DataFrame, season: str, n_games: int) -> list[dict]:
    m = misses(pt)
    ch = pt[pt.batter_challenged.astype(bool)]
    won = ch.challenge_overturned.astype(bool)
    tg = 2 * n_games
    rows = [
        {"quantity": "games", "value": n_games, "n": n_games, "se": np.nan},
        {"quantity": "batter challenges", "value": len(ch), "n": len(ch), "se": np.nan},
        {"quantity": "batter challenges per team-game", "value": len(ch) / tg, "n": tg, "se": np.nan},
        {"quantity": "umpire misses on hitters (true balls called strikes, token in hand)", "value": len(m), "n": len(m), "se": np.nan},
        {"quantity": "misses per team-game", "value": len(m) / tg, "n": tg, "se": np.nan},
        {"quantity": "share of misses challenged", "value": m.chal.mean(), "n": len(m), "se": se_p(m.chal.mean(), len(m))},
        {"quantity": "overturn rate, batter challenges", "value": won.mean(), "n": len(ch), "se": se_p(won.mean(), len(ch))},
        {"quantity": "share of batter challenges that were true balls", "value": (ch.abs_edge_in > 0).mean(), "n": len(ch), "se": se_p((ch.abs_edge_in > 0).mean(), len(ch))},
        {"quantity": "median edge of batter challenges (in; + outside)", "value": ch.abs_edge_in.median(), "n": len(ch), "se": np.nan},
        {"quantity": "median edge of LOST batter challenges (in inside)", "value": -ch.abs_edge_in[~won].median(), "n": int((~won).sum()), "se": np.nan},
        {"quantity": "share of batter challenges with two strikes", "value": (ch.strikes_before == 2).mean(), "n": len(ch), "se": se_p((ch.strikes_before == 2).mean(), len(ch))},
        {"quantity": "share of batter challenges with three balls", "value": (ch.balls_before == 3).mean(), "n": len(ch), "se": se_p((ch.balls_before == 3).mean(), len(ch))},
        {"quantity": "share of batter challenges in the 7th or later", "value": (ch.inning >= 7).mean(), "n": len(ch), "se": se_p((ch.inning >= 7).mean(), len(ch))},
        {"quantity": "share of batter challenges in a close game (within 1 run)", "value": ch.close.mean(), "n": len(ch), "se": se_p(ch.close.mean(), len(ch))},
        {"quantity": "share of misses challenged, two strikes", "value": m[m.strikes_before == 2].chal.mean(), "n": int((m.strikes_before == 2).sum()), "se": se_p(m[m.strikes_before == 2].chal.mean(), int((m.strikes_before == 2).sum()))},
        {"quantity": "share of misses challenged, 7th or later", "value": m[m.inning >= 7].chal.mean(), "n": int((m.inning >= 7).sum()), "se": se_p(m[m.inning >= 7].chal.mean(), int((m.inning >= 7).sum()))},
        {"quantity": "share of misses challenged, close and 7th or later", "value": m[m.close & (m.inning >= 7)].chal.mean(), "n": int((m.close & (m.inning >= 7)).sum()), "se": se_p(m[m.close & (m.inning >= 7)].chal.mean(), int((m.close & (m.inning >= 7)).sum()))},
        {"quantity": "strike-three misses unchallenged per team-game", "value": ((m.strikes_before == 2) & ~m.chal).sum() / tg, "n": int((m.strikes_before == 2).sum()), "se": np.nan},
    ]
    for k in ("above", "below", "side", "corner"):
        mm = m[m.direction == k]
        rows.append({"quantity": f"share of misses challenged, {k}", "value": mm.chal.mean(), "n": len(mm), "se": se_p(mm.chal.mean(), len(mm))})
        rows.append({"quantity": f"share of misses that are {k}", "value": len(mm) / len(m), "n": len(m), "se": np.nan})
    for k, mm in (("0-1 in", m[m.abs_edge_in <= 1]), ("1-2 in", m[(m.abs_edge_in > 1) & (m.abs_edge_in <= 2)]), ("2+ in", m[m.abs_edge_in > 2])):
        rows.append({"quantity": f"share of misses challenged, {k} outside", "value": mm.chal.mean(), "n": len(mm), "se": se_p(mm.chal.mean(), len(mm))})
    for r in rows:
        r["season"] = season
    return rows


def month_index(d: pd.Series) -> np.ndarray:
    """Months since July 1, as a decimal."""
    t = pd.to_datetime(d)
    return ((t - pd.Timestamp(t.dt.year.iloc[0], 7, 1)).dt.days / 30.44).to_numpy()


def logit_trend(y: np.ndarray, t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted logit of y on (1, t): coefficients and a covariance that allows for the weights."""
    X, beta = np.column_stack([np.ones_like(t), t]), np.zeros(2)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-X @ beta))
        step = np.linalg.solve((X * (w * mu * (1 - mu))[:, None]).T @ X, X.T @ (w * (y - mu)))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    mu = 1 / (1 + np.exp(-X @ beta))
    bread = np.linalg.inv((X * (w * mu * (1 - mu))[:, None]).T @ X)
    meat = (X * (w ** 2 * (y - mu) ** 2)[:, None]).T @ X
    return beta, bread @ meat @ bread


def same_clubs() -> pd.DataFrame:
    """Postseason win rate by initiator against the same clubs' regular-season rate, each club
    weighted by its postseason challenges. se carries the binomial noise of both sides.
    trend_* is a sensitivity check: the clubs' win rate run forward along its in-season trend to
    the postseason dates, with challenges weighted like the baseline; trend_pooled_* uses the
    clubs' unweighted slope, which is less noisy, from the same baseline. challenges_* are per team-game, the regular rate weighted by each
    club's postseason games."""
    reg, post = (pd.read_parquet(PROCESSED / f"challenges_{x}.parquet") for x in ("mlb_2026", "mlb_2026_post"))
    gr, gp = (pd.read_csv(PROCESSED / f"game_summaries_{x}.csv") for x in ("mlb_2026", "mlb_2026_post"))
    n_reg, n_post = (pd.concat([g.home_id, g.away_id]).value_counts() for g in (gr, gp))
    rows = []
    for role in ("batter", "catcher"):
        r, p = reg[reg.initiator_role == role], post[post.initiator_role == role]
        w = p.groupby("challenge_team_id").size()
        g = r[r.challenge_team_id.isin(w.index)].groupby("challenge_team_id").is_overturned.agg(["mean", "size"]).reindex(w.index)
        base, rate, n = (g["mean"] * w).sum() / w.sum(), p.is_overturned.mean(), len(p)
        v_base = (w ** 2 * g["mean"] * (1 - g["mean"]) / g["size"]).sum() / w.sum() ** 2
        se = np.sqrt(se_p(rate, n) ** 2 + v_base)
        x = r[r.challenge_team_id.isin(w.index)]
        beta, cov = logit_trend(x.is_overturned.to_numpy(float), month_index(x.game_date),
                                (x.challenge_team_id.map(w) / x.challenge_team_id.map(g["size"])).to_numpy(float) * len(x) / w.sum())
        at = np.array([1.0, month_index(p.game_date).mean()])
        tb = 1 / (1 + np.exp(-at @ beta))
        tse = np.sqrt(se_p(rate, n) ** 2 + (tb * (1 - tb)) ** 2 * (at @ cov @ at))
        t = month_index(x.game_date)
        beta1, cov1 = logit_trend(x.is_overturned.to_numpy(float), t, np.ones(len(x)))
        ahead = at[1] - t.mean()
        pb = 1 / (1 + np.exp(-(np.log(base / (1 - base)) + beta1[1] * ahead)))
        pse = np.sqrt(se_p(rate, n) ** 2 + v_base + (pb * (1 - pb) * ahead) ** 2 * cov1[1, 1])
        c_reg = (r.groupby("challenge_team_id").size().reindex(n_post.index).fillna(0) / n_reg.reindex(n_post.index) * n_post).sum() / n_post.sum()
        # challenges cluster by game, so the volume test uses the spread across postseason team-games
        sides = pd.concat([gp[["game_pk", c]].set_axis(["game_pk", "team"], axis=1) for c in ("home_id", "away_id")])
        per_game = sides.merge(p.groupby(["game_pk", "challenge_team_id"]).size().rename("k").reset_index(), how="left",
                               left_on=["game_pk", "team"], right_on=["game_pk", "challenge_team_id"]).k.fillna(0)
        rows.append({"initiator": role, "n_post": n, "regular_same_clubs": base, "postseason": rate, "gain": rate - base, "se": se,
                     "z": (rate - base) / se, "trend_baseline": tb, "trend_gain": rate - tb, "trend_z": (rate - tb) / tse,
                     "trend_pooled_baseline": pb, "trend_pooled_gain": rate - pb, "trend_pooled_z": (rate - pb) / pse,
                     "challenges_regular_same_clubs": c_reg, "challenges_post": n / n_post.sum(),
                     "challenges_z": (n - c_reg * n_post.sum()) / (per_game.std(ddof=1) * np.sqrt(n_post.sum()))})
    return pd.DataFrame(rows)


def same_players() -> pd.DataFrame:
    """Postseason win rate by initiator against the same players' own regular-season rates, each
    player weighted by his postseason challenges. Players with no regular-season challenge are
    dropped. The SE carries the binomial noise of both the postseason and each player's season."""
    reg, post = (pd.read_parquet(PROCESSED / f"challenges_{x}.parquet") for x in ("mlb_2026", "mlb_2026_post"))
    rows = []
    for role in ("batter", "catcher"):
        p = post[post.initiator_role == role].groupby("initiator_id").is_overturned.agg(["size", "sum"])
        r = reg[reg.initiator_role == role].groupby("initiator_id").is_overturned.agg(["size", "sum"]).reindex(p.index).fillna(0)
        keep = r["size"] > 0
        dropped = int(p["size"][~keep].sum())
        p, r = p[keep], r[keep]
        n, own = p["size"].sum(), r["sum"] / r["size"]
        base, rate = (own * p["size"]).sum() / n, p["sum"].sum() / n
        se = np.sqrt(se_p(rate, n) ** 2 + (p["size"] ** 2 * own * (1 - own) / r["size"]).sum() / n ** 2)
        rows.append({"initiator": role, "players": len(p), "regular_won": int(r["sum"].sum()), "regular_n": int(r["size"].sum()),
                     "regular_weighted": base, "post_won": int(p["sum"].sum()), "post_n": int(n), "postseason": rate,
                     "gain": rate - base, "se": se, "z": (rate - base) / se, "post_dropped": dropped})
    return pd.DataFrame(rows)


def world_series() -> pd.DataFrame:
    """Challenges and overturns in each World Series game, by club, hitters against battery.
    The World Series is the last series: the games between the clubs of the final postseason game."""
    games = pd.read_csv(PROCESSED / "games_mlb_2026_post.csv").sort_values("game_date")
    clubs = {games.home_id.iloc[-1], games.away_id.iloc[-1]}
    ws = games[[{h, a} == clubs for h, a in zip(games.home_id, games.away_id)]].reset_index(drop=True)
    pt = pd.read_parquet(PROCESSED / "pitch_table_mlb_2026_post.parquet", columns=["home_id", "away_id", "home_team", "away_team"])
    names = {**dict(zip(pt.home_id, pt.home_team)), **dict(zip(pt.away_id, pt.away_team))}
    ch = pd.read_parquet(PROCESSED / "challenges_mlb_2026_post.parquet")
    rows = []
    for i, g in ws.iterrows():
        for tid in (g.away_id, g.home_id):
            c = ch[(ch.game_pk == g.game_pk) & (ch.challenge_team_id == tid)]
            r = {"game": i + 1, "date": g.game_date, "club": names[tid]}
            for lab, x in (("hitters", c[c.initiator_role == "batter"]), ("battery", c[c.initiator_role != "batter"])):
                r[lab], r[f"{lab}_overturned"] = len(x), int(x.is_overturned.sum())
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    reg, post = load("mlb_2026"), load("mlb_2026_post")
    g_reg = int(pd.read_csv(PROCESSED / "game_summaries_mlb_2026.csv").game_pk.nunique())
    g_post = int(pd.read_csv(PROCESSED / "game_summaries_mlb_2026_post.csv").game_pk.nunique())

    rows = summarize(reg, "regular", g_reg) + summarize(post, "postseason", g_post)
    cmp_ = pd.DataFrame(rows).pivot(index="quantity", columns="season", values=["value", "n", "se"])
    cmp_.columns = [f"{b}_{a}" for a, b in cmp_.columns]
    order = [r["quantity"] for r in rows[: len(rows) // 2]]
    cmp_ = cmp_.loc[order, ["regular_value", "regular_n", "regular_se", "postseason_value", "postseason_n", "postseason_se"]]
    cmp_.to_csv(PROCESSED / "postseason_comparison_post.csv")
    pd.set_option("display.width", 200)
    print("=== regular vs postseason, batter challenges ===")
    print(cmp_.round(4).to_string())

    sc = same_clubs()
    sc.to_csv(PROCESSED / "same_clubs_post.csv", index=False)
    print("\n=== overturn rate, postseason against the same clubs' regular seasons ===")
    print(sc.set_index("initiator").T.round(3).to_string())

    sp = same_players()
    sp.to_csv(PROCESSED / "same_players_post.csv", index=False)
    print("\n=== overturn rate, postseason against the same players' own regular seasons ===")
    print(sp.round(3).to_string(index=False))
    d, dse = sp.gain.iloc[0] - sp.gain.iloc[1], np.hypot(sp.se.iloc[0], sp.se.iloc[1])
    print(f"hitters' gain minus catchers' gain: {d:+.3f} +/- {dse:.3f} (z = {d / dse:.2f})")

    ws = world_series()
    ws.to_csv(PROCESSED / "world_series_post.csv", index=False)
    print("\n=== World Series challenges by game ===")
    print(ws.to_string(index=False))

    # monthly learning curve, regular season
    m = misses(reg)
    ch = reg[reg.batter_challenged.astype(bool)]
    mon = pd.DataFrame({
        "misses": m.groupby("month").size(),
        "share_challenged": m.groupby("month").chal.mean(),
        "challenges": ch.groupby("month").size(),
        "overturn_rate": ch.groupby("month").challenge_overturned.apply(lambda s: s.astype(bool).mean()),
        "share_high_misses_challenged": m[m.direction == "above"].groupby("month").chal.mean(),
        "share_low_misses_challenged": m[m.direction == "below"].groupby("month").chal.mean(),
        "team_games": reg.groupby("month").game_pk.nunique() * 2,
    })
    mon["challenges_per_team_game"] = mon.challenges / mon.team_games
    mon["se_share"] = np.sqrt(mon.share_challenged * (1 - mon.share_challenged) / mon.misses)
    mon["se_overturn"] = np.sqrt(mon.overturn_rate * (1 - mon.overturn_rate) / mon.challenges)
    mon.index.name = "month"
    mon.to_csv(PROCESSED / "monthly_trend_post.csv")
    print("\n=== regular season by month ===")
    print(mon.round(3).to_string())

    # team spread
    tr = m.groupby("team").chal.agg(misses="size", share_challenged="mean")
    mp = misses(post)
    tp = mp.groupby("team").chal.agg(misses_post="size", share_challenged_post="mean")
    chp = post[post.batter_challenged.astype(bool)].groupby("team").size().rename("batter_challenges_post")
    gp = pd.concat([post.groupby("team").game_pk.nunique().rename("games_post")], axis=1)
    teams = tr.join(tp, how="left").join(chp, how="left").join(gp, how="left").sort_values("share_challenged", ascending=False)
    teams["rank_regular"] = np.arange(1, len(teams) + 1)
    teams.to_csv(PROCESSED / "team_rates_post.csv")
    print("\n=== share of hitters' misses challenged by team (regular rank 1 = highest); postseason teams ===")
    print(f"regular: min {tr.share_challenged.min():.3f}, median {tr.share_challenged.median():.3f}, max {tr.share_challenged.max():.3f}")
    print(teams[teams.games_post.notna()].round(3).to_string())

    # direction x distance, both seasons
    out = []
    for season, mm in (("regular", m), ("postseason", mp)):
        for k in ("above", "below", "side", "corner", "all"):
            x = mm if k == "all" else mm[mm.direction == k]
            for band, bm in (("0-1", x.abs_edge_in <= 1), ("1-2", (x.abs_edge_in > 1) & (x.abs_edge_in <= 2)), ("2+", x.abs_edge_in > 2), ("all", x.abs_edge_in > 0)):
                y = x[bm]
                out.append({"season": season, "direction": k, "band_in": band, "misses": len(y), "share_challenged": y.chal.mean() if len(y) else np.nan})
    dd = pd.DataFrame(out)
    dd.to_csv(PROCESSED / "direction_post.csv", index=False)
    print("\n=== share of misses challenged by direction (all distances) ===")
    print(dd[dd.band_in == "all"].pivot(index="direction", columns="season", values=["misses", "share_challenged"]).round(3).to_string())


if __name__ == "__main__":
    main()
