#!/bin/bash
# Ground-truth instances for DashCop's scorer, for the val and test videos (work/scoring_gt/<split>/gt_instances).
source "$(dirname "$0")/common.sh"
source work/paths.env
mkdir -p work/scoring_gt
echo '{"train": [], "val": [], "test": []}' > work/scoring_gt/empty_splits.json
for S in val test; do
  python evaluation/export_detector_tracks.py --split $S --mode B --out work/scoring_gt/tracks_$S
  python classifier/prepare.py --videos_root "$VIDEOS_ROOT" --ann_root "$ANN_ROOT" --rm_preds_dir work/scoring_gt/tracks_$S \
         --splits_json work/scoring_gt/empty_splits.json --out work/scoring_gt/$S --workers "$WORKERS"
done
echo "scoring inputs ready"
