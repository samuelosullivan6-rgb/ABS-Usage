"""Pull and build the ACC tables: every ACC-vs-ACC game with pitch tracking in the MLB
StatsAPI since 2022, and the Division II games played with ABS challenges.

Usage: python scripts/15_acc_pull.py [--start 2022] [--end 2026]
Feeds are cached in data/raw/statsapi_college/. Outputs (data/processed/):
  acc_games.csv           one row per game: season, date, venue, tournament or not, tracked share
  acc_pitches.parquet     one row per pitch, with the ABS zone rebuilt from listed height
  acc_reviews.csv         one row per replay review
  d2_abs_games.csv        Division II games with an ABS ledger, and the ledger check
  d2_abs_challenges.csv   one row per Division II ABS challenge
  acc_build_report.txt    coverage and validation
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abs_judgment.college import (  # noqa: E402
    ACC_TEAMS, ACC_TOURNAMENT_VENUES, D2_ABS_VENUES, add_calls, add_geometry, base_states, height_inches,
    is_acc_game, replay_reviews,
)
from abs_judgment.config import COLLEGE_SPORT_ID, COLLEGE_TOKENS_PER_GAME, PROCESSED, RAW_COLLEGE  # noqa: E402
from abs_judgment.statsapi import extract_game, fetch_feed, list_games  # noqa: E402

MIN_TRACKED = 0.9  # a game counts as tracked when this share of its pitches has a trajectory


def rows_for(pk: int, tokens: int) -> tuple[pd.DataFrame, list[dict], dict, dict]:
    feed = fetch_feed(pk, RAW_COLLEGE)
    pitches, challenges, summary = extract_game(feed, tokens_per_game=tokens)
    heights = {p["id"]: height_inches(p.get("height")) for p in feed["gameData"]["players"].values()}
    states = base_states(feed)
    for r in pitches:
        r["batter_height_in"] = heights.get(r["batter_id"], np.nan)
        r["base_state"] = states.get((r["at_bat_number"], r["event_index"]), 0)
    return pd.DataFrame(pitches), challenges, summary, feed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2022)
    ap.add_argument("--end", type=int, default=2026)
    a = ap.parse_args()

    games = {}
    for y in range(a.start, a.end + 1):
        for g in list_games(f"{y}-01-15", f"{y}-06-05", sport_id=COLLEGE_SPORT_ID, game_type="R,E,S,F,D,L,W,P"):
            games[g["game_pk"]] = {**g, "season": y}  # a suspended game is listed twice
    acc = [g for g in games.values() if is_acc_game(g["home_id"], g["away_id"], g["season"])]
    d2 = [g for g in games.values() if g["game_date"][5:] < "02-05"]  # filtered on the ABS ledger below
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda g: fetch_feed(g["game_pk"], RAW_COLLEGE), acc + d2))

    rep = ["# ACC build report", f"college games listed {len(games)}; ACC against ACC {len(acc)}"]

    # ---- ACC ---------------------------------------------------------------
    P, R, G = [], [], []
    for g in sorted(acc, key=lambda g: (g["game_date"], g["game_pk"])):
        pt, _, _, feed = rows_for(g["game_pk"], COLLEGE_TOKENS_PER_GAME)
        if (feed["gameData"].get("absChallenges") or {}).get("hasChallenges"):
            raise SystemExit(f"game {g['game_pk']} was played with ABS challenges: score them, do not simulate")
        # without an ABS ledger a "pitch result" review is an ordinary replay review
        for c in ("challenged", "challenge_at_play_level"):
            pt[c] = False
        pt["challenge_overturned"] = None
        venue = feed["gameData"]["venue"]["name"]
        tracked = float(pt[["x0", "vy0", "ay"]].notna().all(axis=1).mean())
        tournament = venue in ACC_TOURNAMENT_VENUES and g["game_date"][5:] >= "05-15"
        ls = feed["liveData"]["linescore"]["teams"]
        G.append({"season": g["season"], "game_pk": g["game_pk"], "game_date": g["game_date"], "venue": venue,
                  "tournament": tournament, "away_id": g["away_id"], "home_id": g["home_id"],
                  "away": ACC_TEAMS[g["away_id"]], "home": ACC_TEAMS[g["home_id"]],
                  "away_runs": ls["away"].get("runs"), "home_runs": ls["home"].get("runs"),
                  "innings": int(pt.inning.max()), "pitches": len(pt), "tracked": tracked, "used": tracked >= MIN_TRACKED})
        P.append(pt.assign(season=g["season"], tournament=tournament))
        for r in replay_reviews(feed):
            R.append({**r, "season": g["season"], "tournament": tournament, "team": ACC_TEAMS.get(r["team_id"])})
    G = pd.DataFrame(G)
    pt = add_calls(add_geometry(pd.concat(P, ignore_index=True)))
    pt = pt[pt.game_pk.isin(G[G.used].game_pk)]
    called = pt[pt.called]
    rep.append(f"tracked in at least {MIN_TRACKED:.0%} of pitches: {int(G.used.sum())} games, {len(pt):,} pitches, {len(called):,} ball/strike calls")
    rep.append(G.groupby(["season", "tournament"]).agg(games=("used", "size"), used=("used", "sum"), pitches=("pitches", "sum")).to_string())
    rep.append(f"batter height missing on {pt.batter_height_in.isna().mean():.4f} of pitches")
    for y, d in pt.groupby("season"):
        rep.append(f"{y}: feed zone top / listed height {(d.feed_sz_top / d.batter_height_in * 12).median():.4f}; "
                   f"rebuilt top minus feed top, median {12 * (d.sz_top - d.feed_sz_top).median():+.2f} in, "
                   f"95th percentile of the absolute gap {12 * (d.sz_top - d.feed_sz_top).abs().quantile(0.95):.2f} in")
    G.to_csv(PROCESSED / "acc_games.csv", index=False)
    pt.to_parquet(PROCESSED / "acc_pitches.parquet", index=False)
    pd.DataFrame(R).to_csv(PROCESSED / "acc_reviews.csv", index=False)

    # ---- Division II with real ABS challenges --------------------------------
    C, L = [], []
    for g in sorted(d2, key=lambda g: (g["game_date"], g["game_pk"])):
        feed = fetch_feed(g["game_pk"], RAW_COLLEGE)
        led = feed["gameData"].get("absChallenges") or {}
        venue = feed["gameData"]["venue"]["name"]
        if not led.get("hasChallenges") or venue not in D2_ABS_VENUES:
            continue
        start = {s: led[s]["remaining"] + led[s]["usedFailed"] for s in ("home", "away")}
        p, ch, s, _ = rows_for(g["game_pk"], max(start.values()))
        p = add_calls(add_geometry(p))
        key = ["at_bat_number", "pitch_number"]
        ch = pd.DataFrame(ch)
        if len(ch):
            ch = ch.merge(p[key + ["abs_edge_in", "direction", "feed_sz_top", "sz_top"]], on=key, how="left")
            C.append(ch.assign(season=g["season"]))
        L.append({"season": g["season"], "game_pk": g["game_pk"], "game_date": g["game_date"], "venue": venue,
                  "innings": s["n_innings"], "start_home": start["home"], "start_away": start["away"],
                  "challenges": len(ch), "ledger_match": s["ledger_match"]})
    C, L = pd.concat(C, ignore_index=True), pd.DataFrame(L)
    C.to_csv(PROCESSED / "d2_abs_challenges.csv", index=False)
    L.to_csv(PROCESSED / "d2_abs_games.csv", index=False)
    agree = (C.final_is_strike.astype(bool) == (C.abs_edge_in <= 0))[C.abs_edge_in.notna()]
    rep.append(f"Division II ABS games {len(L)}, challenges {len(C)}; per-team counts match the ledger in {L.ledger_match.mean():.3f} of games")
    rep.append(f"  rebuilt zone agrees with the ABS ruling on {agree.mean():.4f} of {len(agree)} challenged pitches")
    rep.append("  starting challenges by season: " + str({int(y): sorted(set(d.start_home) | set(d.start_away)) for y, d in L.groupby("season")}))
    (PROCESSED / "acc_build_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
