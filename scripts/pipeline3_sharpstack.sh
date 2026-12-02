#!/bin/bash
# Pipeline III · SharpStack: fine-tuned detector + union-box tracker + 11 ConvNeXt classifiers + per-model combiner.
# Needs: 1_prepare_data.sh, 2_train_detector.sh, 3_build_scoring_gt.sh.   Reported: val 74.51, test 68.75.
source "$(dirname "$0")/common.sh"
source scripts/base_classifiers.sh
# the 11 classifiers (trained once; skipped if Pipeline II already trained them)
[ -f work/tracks/motorcycle/splits.json ] || bash scripts/build_tracks.sh motorcycle
[ -f work/tracks/union_short/splits.json ] || bash scripts/build_tracks.sh union_short --track_on union --buffer 60 --tau 0.1 --match 0.9
[ -f work/models/convnext_t_motorcycle_s1/best.pt ] || train_base11
# 1) sharper detector
[ -f runs/detector/finetuned_yolov8m/pred_train.csv ] || bash scripts/finetune_detector.sh
# 2) TrackStack's tracker on the new detections
bash scripts/build_tracks.sh union_finetuned --track_on union --tau 0.1 --buffer 120 --match 0.95 --det runs/detector/finetuned_yolov8m
# 3) the 11 classifiers on the new tracks, 4) per-model combiner, 5) score
predict_base11 union_finetuned
ALL=""; for m in $BASE11; do ALL="$ALL:${m}__on_union_finetuned"; done
COMBINER_ARGS=--per_model bash scripts/score.sh pipeline3_sharpstack union_finetuned "sharpstack=${ALL#:}"
bash scripts/ceiling.sh union_finetuned --track_on union --tau 0.1 --buffer 120 --match 0.95 --det runs/detector/finetuned_yolov8m   # reported: 78.9
