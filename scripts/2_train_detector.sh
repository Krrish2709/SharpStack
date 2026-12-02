#!/bin/bash
# Base detector: YOLOv8-m (COCO weights), riders + motorcycles, 1280 px, 7 epochs; then detections on every labelled frame.
source "$(dirname "$0")/common.sh"
R=runs/detector/base_yolov8m
python detection/train_yolo.py --project runs/detector --name base_yolov8m -- model=yolov8m.pt \
       data=outputs/detector_data/detector.yaml epochs=7 imgsz=1280 batch=8 optimizer=Adam lr0=0.01 \
       seed=0 deterministic=True workers="$WORKERS" save_period=5 plots=True
find "$ROOT/outputs/frames/images/train" -name "*.jpg" | sort > work/train_frames.txt
for S in val test; do
  python detection/predict_yolo.py --weights $R/weights/best.pt --split $S --imgsz 1280 --batch 16 --cls-map 0:2,1:3 --out $R/pred_$S.csv
done
python detection/predict_yolo.py --weights $R/weights/best.pt --list work/train_frames.txt --imgsz 1280 --batch 16 --cls-map 0:2,1:3 --out $R/pred_train.csv
for S in val test; do python tracking/instances.py --split $S --conf 0.2 --tau 0.3; done
echo "base detector ready"
