"""Paths and season constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RAW_STATSAPI = RAW / "statsapi"
RAW_STATCAST = RAW / "statcast"
RAW_STATCAST_POST = RAW / "statcast_post"
RAW_SAVANT = RAW / "savant"
RAW_COLLEGE = RAW / "statsapi_college"

for _d in (RAW_STATSAPI, RAW_STATCAST, RAW_STATCAST_POST, RAW_SAVANT, RAW_COLLEGE, PROCESSED):
    _d.mkdir(parents=True, exist_ok=True)

# Verified from https://statsapi.mlb.com/api/v1/seasons?sportId=1&season=2026
SEASONS = {
    (2026, 1): {"start": "2026-03-25", "end": "2026-09-27", "game_type": "R", "label": "mlb_2026"},
    # 2025 MLB had no ABS; Statcast only, for year-over-year chase change.
    (2025, 1): {"start": "2025-03-27", "end": "2025-09-28", "game_type": "R", "label": "mlb_2025"},
    # Triple-A 2025 (sportId 11). Challenge events exist but omit the initiating player.
    (2025, 11): {"start": "2025-03-28", "end": "2025-09-21", "game_type": "R", "label": "aaa_2025"},
}

# Postseason: Wild Card (F), Division (D), League Championship (L), World Series (W).
# StatsAPI lists them under gameType "F,D,L,W"; Savant's Statcast search under hfGT "PO".
# Outputs carry the _post suffix so the regular-season tables are never overwritten.
POSTSEASON = {
    2026: {"start": "2026-09-28", "end": "2026-11-05", "game_type": "F,D,L,W", "statcast_game_type": "PO",
           "label": "mlb_2026_post"},
}

MLB_SPORT_ID = 1
AAA_SPORT_ID = 11
COLLEGE_SPORT_ID = 22

# ABS rules as observed in 2026 MLB feeds. Starting tokens per team per game.
TOKENS_PER_GAME = 2
# 2027 NCAA experimental rule as reported by Baseball America: three per team, kept on a win,
# one in each extra inning for a team that starts it with none.
COLLEGE_TOKENS_PER_GAME = 3

USER_AGENT = "abs-judgment-research/0.1 (personal research; contact via GitHub)"
