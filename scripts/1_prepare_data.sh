#!/bin/bash
# Annotations -> train/val/test split, labelled frames, detector dataset, ground-truth tracks and video map.
source "$(dirname "$0")/common.sh"
source work/paths.env
python data_prep/parse_annotations.py --root data/RideSafe-400 --out outputs/annotations      # split: test = videoset1
python data_prep/extract_frames.py --root data/RideSafe-400 --prep outputs/annotations --out outputs/frames \
       --workers "$WORKERS" --max-side 1920                                                    # every labelled frame, 1920 px
python data_prep/make_frame_lists.py                                                           # frame subsets + native video sizes
python data_prep/build_yolo_labels.py                                                          # YOLO labels for every labelled frame
python data_prep/build_detector_dataset.py                                                     # rider + motorcycle detector dataset
python classifier/export_gt_tracks.py --ann_root "$ANN_ROOT" --splits_json outputs/annotations/splits.json --out work/gt_tracks
python classifier/prepare.py --videos_root "$VIDEOS_ROOT" --ann_root "$ANN_ROOT" --rm_preds_dir work/gt_tracks \
       --splits_json outputs/annotations/splits.json --out work/prepared --workers "$WORKERS"   # video map used by tracking
echo "data ready"
