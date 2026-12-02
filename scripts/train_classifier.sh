#!/bin/bash
# Usage: [MIN_AREA=0.01] [DOM_W=2] bash scripts/train_classifier.sh NAME TRACKS EPOCHS [classifier/train.py options]
# Trains one track classifier on work/tracks/TRACKS, then predicts val + test (work/predictions/NAME).
#   MIN_AREA=0.01  drop tracks that never exceed 1% of the frame
#   DOM_W=2        oversample training videos recorded in November 2021 (name prefix 202111) x2
source "$(dirname "$0")/common.sh"
NAME=$1; TRACKS=$2; EPOCHS=$3; shift 3
R=$ROOT/work/models/$NAME; mkdir -p "$R"
(cd classifier && python train.py --data "$ROOT/work/tracks/$TRACKS" --out "$R" "$@" --epochs "$EPOCHS" --workers "$WORKERS")
bash "$ROOT/scripts/predict_classifier.sh" "$NAME" "$NAME" "$TRACKS"
