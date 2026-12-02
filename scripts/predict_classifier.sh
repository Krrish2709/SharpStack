#!/bin/bash
# Usage: [MIN_AREA=0.01] bash scripts/predict_classifier.sh OUT_NAME MODEL_NAME TRACKS
# Runs a trained classifier (work/models/MODEL_NAME/best.pt) on the val and test tracks of work/tracks/TRACKS and
# stores the per-track probabilities in work/predictions/OUT_NAME/pred_{val,test}/_probs.json.
source "$(dirname "$0")/common.sh"
OUTN=$1; MODEL=$2; TRACKS=$3
D=$ROOT/work/tracks/$TRACKS; R=$ROOT/work/models/$OUTN; mkdir -p "$R"
[ "$OUTN" = "$MODEL" ] || ln -sfn "$ROOT/work/models/$MODEL/best.pt" "$R/best.pt"
for S in val test; do
  python - "$D" "$R" "$S" <<'PY'
import json, sys
D, R, S = sys.argv[1:4]; d = json.load(open(f"{D}/splits.json")); d2 = dict(d); d2["test"] = d[S]
json.dump(d2, open(f"{R}/splits_{S}.json", "w"))
PY
  mkdir -p "$R/data_$S"; ln -sfn "$D/crops" "$R/data_$S/crops"; cp "$R/splits_$S.json" "$R/data_$S/splits.json"
  (cd classifier && python predict.py --data "$R/data_$S" --ckpt "$R/best.pt" --out "$R/pred_$S" --threshold 0.5 --workers "$WORKERS")
  mkdir -p "$ROOT/work/predictions/$OUTN/pred_$S"; cp "$R/pred_$S/_probs.json" "$ROOT/work/predictions/$OUTN/pred_$S/_probs.json"
done
echo "predictions: work/predictions/$OUTN"
