#!/bin/bash
# Pipeline II · TrackStack: union-box tracker + 25 ConvNeXt classifiers + per-model logistic-regression combiner.
# Needs: 1_prepare_data.sh, 2_train_detector.sh, 3_build_scoring_gt.sh.   Reported: val 76.10, test 66.86.
source "$(dirname "$0")/common.sh"
source scripts/base_classifiers.sh
[ -f work/tracks/motorcycle/splits.json ] || bash scripts/build_tracks.sh motorcycle
bash scripts/build_tracks.sh union_short --track_on union --buffer 60 --tau 0.1 --match 0.9
# TrackStack tracks: union box (motorcycle + riders), memory 120 frames, loose matching 0.95, association 0.1
bash scripts/build_tracks.sh union --track_on union --tau 0.1 --buffer 120 --match 0.95
train_base11
# 14 classifiers trained on the union tracks
for s in 0 1 2 3 4 5 6 7 8 9; do MIN_AREA=0.01 $T convnext_t_union_s$s union 6 $CNX --seed $s; done
for s in 0 1; do
  MIN_AREA=0.01 $T convnext_s_union_s$s union 6 $CNXS --seed $s
  MIN_AREA=0.01 $T convnext_t_graph_union_s$s union 6 $GRAPH --seed $s
done
predict_base11 union
ALL=""; for m in $BASE11; do ALL="$ALL:${m}__on_union"; done
for m in convnext_t_union_s{0..9} convnext_s_union_s0 convnext_s_union_s1 convnext_t_graph_union_s0 convnext_t_graph_union_s1; do ALL="$ALL:$m"; done
COMBINER_ARGS=--per_model bash scripts/score.sh pipeline2_trackstack union "trackstack=${ALL#:}"
bash scripts/ceiling.sh union --track_on union --tau 0.1 --buffer 120 --match 0.95      # reported ceiling: test 76.8
