#!/bin/bash
# The 11 ConvNeXt track classifiers shared by TrackStack and SharpStack (trained on the motorcycle and union_short tracks).
# Sourced by the pipeline scripts: defines BASE11 (combiner order) and train_base11.
BASE11="convnext_t_16f_union_short_s0 convnext_s_union_short_s0 convnext_t_nov_union_short_s0 convnext_t_union_short_s2 convnext_t_union_short_s3 convnext_t_union_short_s4 convnext_t_graph_union_short_s0 convnext_s_union_short_s1 convnext_t_motorcycle_s0 convnext_t_16f_union_short_s1 convnext_t_motorcycle_s1"
CNX="--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2"
CNXS="--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2"
GRAPH="--backbone convnext_tiny --size 288 --batch 12 --val_clips 2"
T="bash $ROOT/scripts/train_classifier.sh"
train_base11() {
  # ConvNeXt-T on the motorcycle tracks (no 1% filter)
  $T convnext_t_motorcycle_s0 motorcycle 6 --no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 1 --seed 0
  $T convnext_t_motorcycle_s1 motorcycle 4 --no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 1 --seed 1
  # on the union_short tracks, dropping tracks that never exceed 1% of the frame
  for s in 2 3 4; do MIN_AREA=0.01 $T convnext_t_union_short_s$s union_short 6 $CNX --seed $s; done
  MIN_AREA=0.01 $T convnext_t_graph_union_short_s0 union_short 6 $GRAPH --seed 0
  for s in 0 1; do
    MIN_AREA=0.01 $T convnext_t_16f_union_short_s$s union_short 6 --no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed $s
    MIN_AREA=0.01 $T convnext_s_union_short_s$s union_short 6 $CNXS --seed $s
  done
  MIN_AREA=0.01 DOM_W=2 $T convnext_t_nov_union_short_s0 union_short 6 $CNX --seed 0
}
# run the 11 classifiers on another track set: predictions are named <model>__on_<tracks>
predict_base11() {
  local TRACKS=$1
  for m in $BASE11; do
    MA=0.01; case $m in convnext_t_motorcycle_*) [ "$TRACKS" = union ] && MA=0;; esac
    MIN_AREA=$MA bash "$ROOT/scripts/predict_classifier.sh" "${m}__on_$TRACKS" "$m" "$TRACKS"
  done
}
