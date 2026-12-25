#!/usr/bin/env bash
# Rebuild the pitch table and rerun every analysis for one season label.
# Usage: scripts/run_pipeline.sh [2026]
set -euo pipefail
cd "$(dirname "$0")/.."
SEASON="${1:-2026}"
PY=.venv/bin/python
echo "== build pitch table $SEASON =="
$PY scripts/04_build_pitch_table.py --season "$SEASON" --sport 1
echo "== judgment =="
$PY scripts/05_judgment.py --label "mlb_$SEASON"
echo "== policy, eyes vs approach, reliability (side by side) =="
LOGS="$(mktemp -d)"; trap 'rm -rf "$LOGS"' EXIT
$PY scripts/06_policy.py --label "mlb_$SEASON" > "$LOGS/1" 2>&1 & A=$!
$PY scripts/07_eyes_vs_approach.py --label "mlb_$SEASON" --prev-season "$((SEASON - 1))" --min-challenges 8 15 20 > "$LOGS/2" 2>&1 & B=$!
$PY scripts/10_reliability_checks.py --label "mlb_$SEASON" > "$LOGS/3" 2>&1 & C=$!
STATUS=0
for JOB in $A $B $C; do wait "$JOB" || STATUS=1; done
cat "$LOGS/1" "$LOGS/2" "$LOGS/3"
[ "$STATUS" -eq 0 ] || { echo "a step failed; see above"; exit 1; }
echo "== done =="
