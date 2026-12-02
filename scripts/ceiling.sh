#!/bin/bash
# Usage: bash scripts/ceiling.sh NAME [tracking/build_tracks.py options]
# Ceiling of a detector + tracker: score a perfect classifier (true labels as track scores) on its val/test tracks.
source "$(dirname "$0")/common.sh"
NAME=$1; shift
O=$ROOT/results/ceiling_$NAME; mkdir -p "$O"
for S in val test; do
  python tracking/build_tracks.py --split $S --out "$O/tracks" --workers "$WORKERS" --records_only "$@"
done
(cd classifier && python - "$O" <<'PY'
import json, os, sys
from data import load_split
O = sys.argv[1]; D = O + "/tracks"; S = json.load(open(D + "/splits.json"))
for sp in ("val", "test"):
    T, J, R = load_split(D, S[sp]); os.makedirs(f"{O}/oracle/pred_{sp}", exist_ok=True)
    json.dump({"threshold": 0.5, "track_probs": {t["video"] + "|" + str(t["track"]): float(t["label"]) for t in T}},
              open(f"{O}/oracle/pred_{sp}/_probs.json", "w"))
PY
)
python evaluation/evaluate_dashcop.py --data "$O/tracks" --runs "$O/oracle" --out "$O/ceiling.md" --workers "$WORKERS" --tmp "$O/tmp"
cat "$O/ceiling.md"
