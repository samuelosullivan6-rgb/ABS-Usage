"""College games in the MLB StatsAPI (sportId 22): the ACC, and the Division II
event that has played with ABS challenges.

MLB's feed carries college games played in professional parks, with the same
pitch trajectories as a big-league game. For the ACC that is the conference
tournament (Charlotte or Durham) and a few neutral-site games; games on campus
are not in the feed. No ACC game in it was played with ABS challenges, so the
ACC tables hold what the umpire called, what ABS would have ruled, and the
replay challenges the teams used.

Zone. The feed's strikeZoneTop/Bottom are the ABS bounds (53.5% and 27% of
height) in 2026 only; from 2022 to 2025 they use other fractions (top 52 to 58%
of height). `height_zone` rebuilds the ABS bounds from listed height for every
season, so the seasons are comparable. Listed heights are not measured heights.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .judgment import miss_direction
from .zone import ABS_BOT_FRAC, ABS_TOP_FRAC, edge_distance_in_np, midplate_location_np

# StatsAPI team ids. SMU, the ACC's other recent addition, has no baseball team.
ACC_TEAMS = {
    227: "Boston College", 6020: "California", 6042: "Clemson", 6043: "Duke", 101: "Florida State",
    100: "Georgia Tech", 5467: "Louisville", 236: "Miami", 6027: "North Carolina", 6039: "NC State",
    6034: "Notre Dame", 5424: "Pittsburgh", 6267: "Stanford", 5415: "Virginia", 2293: "Virginia Tech",
    6041: "Wake Forest",
}
ACC_JOINED = {6020: 2025, 6267: 2025}  # first ACC baseball season

ACC_TOURNAMENT_VENUES = {"Truist Field", "Durham Bulls Athletic Park"}
D2_ABS_VENUES = {"Daikin Park", "Minute Maid Park"}  # the same park, renamed

# Second letter of a StatsAPI reviewType (first: M = team challenge, N = umpire review).
# From https://statsapi.mlb.com/api/v1/reviewReasons
REVIEW_REASONS = {
    "A": "tag play", "F": "play at first", "C": "force play", "H": "home run", "O": "fair or foul",
    "D": "catch or drop", "T": "trap play", "J": "pitch result", "I": "hit by pitch", "P": "home-plate collision",
    "E": "slide interference", "M": "timing play", "U": "tag-up play", "B": "touching a base",
    "R": "passing runners", "Y": "runner placement", "S": "stadium boundary", "N": "fan interference",
    "V": "catcher interference", "Q": "rules check", "K": "record keeping", "G": "grounds rule",
    "L": "multiple issues", "X": "other", "W": "defensive shift", "Z": "check swing", "AA": "runner abandonment",
}
_BASES = {"1B": 1, "2B": 2, "3B": 4}
_TRAJ = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "ax", "ay", "az"]


def is_acc_team(team_id: int, season: int) -> bool:
    return team_id in ACC_TEAMS and season >= ACC_JOINED.get(team_id, 0)


def is_acc_game(home_id: int, away_id: int, season: int) -> bool:
    return is_acc_team(home_id, season) and is_acc_team(away_id, season)


def height_inches(text: str | None) -> float:
    """Listed height, 6' 1\" -> 73.0; NaN when missing or malformed."""
    m = re.fullmatch(r"\s*(\d+)'\s*(\d+)\"?\s*", text or "")
    return float(int(m[1]) * 12 + int(m[2])) if m else float("nan")


def height_zone(height_in) -> tuple[np.ndarray, np.ndarray]:
    """ABS top and bottom (feet) from height in inches."""
    h = np.asarray(height_in, float) / 12
    return ABS_TOP_FRAC * h, ABS_BOT_FRAC * h


def base_states(feed: dict) -> dict[tuple[int, int], int]:
    """Runners on before each pitch, as (at_bat_number, event index) -> 1*first + 2*second + 4*third.

    Runner movements carry the index of the event they happened on, so a steal
    during a plate appearance counts from the next pitch."""
    out: dict[tuple[int, int], int] = {}
    half, on = None, 0
    for play in feed["liveData"]["plays"]["allPlays"]:
        h = (play["about"]["inning"], play["about"]["halfInning"])
        if h != half:
            half, on = h, 0
        moves: dict[int, list[tuple[int, dict]]] = {}
        for r in play.get("runners", []):
            moves.setdefault(r["details"].get("playIndex", 10 ** 6), []).append((r["details"]["runner"]["id"], r["movement"]))
        done = set()
        for ev in play["playEvents"]:
            i = ev["index"]
            if ev.get("isPitch"):
                out[(play["atBatIndex"] + 1, i)] = on
            if i in moves:
                on = _apply(on, moves[i])
                done.add(i)
        for i in sorted(set(moves) - done):
            on = _apply(on, moves[i])
    return out


def _apply(on: int, moves: list[tuple[int, dict]]) -> int:
    """Bases after one event. A runner can have several steps on it: the first start
    is the base left and the last end is the base held."""
    by_runner: dict[int, list[dict]] = {}
    for rid, m in moves:
        by_runner.setdefault(rid, []).append(m)
    for ms in by_runner.values():
        on &= ~_BASES.get(ms[0].get("start"), 0)
    for ms in by_runner.values():
        if not any(m.get("isOut") for m in ms):
            on |= _BASES.get(ms[-1].get("end"), 0)
    return on


def replay_reviews(feed: dict) -> list[dict]:
    """Every replay review in a game, team challenges and umpire reviews, nested ones included.
    ABS challenges (type MJ in a game with an ABS ledger) are left out."""
    gd = feed["gameData"]
    has_abs = bool((gd.get("absChallenges") or {}).get("hasChallenges"))
    rows = []
    for play in feed["liveData"]["plays"]["allPlays"]:
        for holder in [play] + play["playEvents"]:
            rd = holder.get("reviewDetails")
            for r in ([rd] + rd.get("additionalReviews", [])) if rd else []:
                code = r.get("reviewType") or ""
                if has_abs and code == "MJ":
                    continue
                rows.append({
                    "game_pk": feed["gamePk"], "game_date": gd["datetime"]["officialDate"],
                    "inning": play["about"]["inning"], "half": play["about"]["halfInning"],
                    "review_type": code, "initiated_by": "team" if code[:1] == "M" else "umpire",
                    "reason": REVIEW_REASONS.get(code[1:], code), "team_id": r.get("challengeTeamId"),
                    "overturned": bool(r.get("isOverturned")),
                })
    return rows


def add_geometry(pt: pd.DataFrame) -> pd.DataFrame:
    """Rebuilt ABS zone, mid-plate location, edge distance and side of the box for each pitch.
    Keeps the feed's own bounds as feed_sz_top / feed_sz_bot."""
    pt = pt.rename(columns={"sz_top": "feed_sz_top", "sz_bot": "feed_sz_bot"}).copy()
    pt["sz_top"], pt["sz_bot"] = height_zone(pt.batter_height_in)
    ok = pt[_TRAJ + ["sz_top", "sz_bot"]].notna().all(axis=1)
    for c in ("mid_x", "mid_z", "abs_edge_in"):
        pt[c] = np.nan
    t = pt[ok]
    x, z = midplate_location_np(*(t[c].to_numpy(float) for c in _TRAJ))
    pt.loc[ok, "mid_x"], pt.loc[ok, "mid_z"] = x, z
    pt.loc[ok, "abs_edge_in"] = edge_distance_in_np(x, z, t.sz_top.to_numpy(float), t.sz_bot.to_numpy(float))
    pt["direction"] = pd.Series(miss_direction(pt.mid_x, pt.mid_z, pt.sz_top, pt.sz_bot), index=pt.index).where(ok)
    return pt


def add_calls(pt: pd.DataFrame) -> pd.DataFrame:
    """The umpire's original ball/strike call on each taken pitch, and whether ABS disagrees.

    side is the team the wrong call hurt: "bat" for a called strike that missed the box,
    "fld" for a called ball that touched it. A pitch that hit the batter is not a call."""
    pt = pt.copy()
    final_strike = pt.is_strike.astype("boolean").fillna(False).astype(bool)
    overturned = pt.challenge_overturned.astype("boolean").fillna(False).astype(bool)
    chal = pt.challenged.astype(bool)
    strike = ((pt.call_code == "C") & ~chal) | (chal & (final_strike != overturned))
    ball = (pt.call_code.isin(["B", "*B"]) & ~chal) | (chal & (final_strike == overturned))
    pt["orig_called_strike"], pt["orig_called_ball"] = strike, ball
    known = pt.abs_edge_in.notna()
    pt["called"] = (strike | ball) & known
    pt["wrong_strike"] = strike & known & (pt.abs_edge_in > 0)
    pt["wrong_ball"] = ball & known & (pt.abs_edge_in <= 0)
    pt["miss"] = pt.wrong_strike | pt.wrong_ball
    pt["side"] = np.where(strike, "bat", np.where(ball, "fld", ""))
    pt["team"] = np.where(strike, pt.bat_team, pt.fld_team)
    pt["e_signed"] = np.where(strike, pt.abs_edge_in, -pt.abs_edge_in)
    return pt
