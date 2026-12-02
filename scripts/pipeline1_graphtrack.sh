#!/bin/bash
# Pipeline I · GraphTrack: graph classifier over each track, ByteTrack on the motorcycle box.
# Needs: 1_prepare_data.sh, 2_train_detector.sh, 3_build_scoring_gt.sh.   Reported: val 60.12, test 49.32.
source "$(dirname "$0")/common.sh"
# tracks: ByteTrack on the motorcycle box, memory 30 frames, match 0.8, association 0.3 (build_tracks.py defaults)
bash scripts/build_tracks.sh motorcycle
# TrackGNN: ResNet-50 features, frame + rider nodes, 3 graph-attention layers, attention pooling
bash scripts/train_classifier.sh resnet50_graph_motorcycle_s0 motorcycle 7 --backbone resnet50 --size 192 --seed 0
RUNS="resnet50_graph_motorcycle_s0" bash scripts/score.sh pipeline1_graphtrack motorcycle
bash scripts/ceiling.sh motorcycle                     # reported ceiling: test 63.2
