#!/bin/bash
# Usage: bash scripts/build_tracks.sh NAME [tracking/build_tracks.py options]
# Builds detections -> instances -> tracks -> crops for train, val and test into work/tracks/NAME.
source "$(dirname "$0")/common.sh"
NAME=$1; shift
for S in train val test; do
  python tracking/build_tracks.py --split $S --out work/tracks/$NAME --size 288 --workers "$WORKERS" "$@"
done
