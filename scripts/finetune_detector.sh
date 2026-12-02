#!/bin/bash
# SharpStack detector: continue training the base detector for 12 epochs at 1280 px (lr0 0.002, no warmup),
# then detections on every labelled frame -> runs/detector/finetuned_yolov8m.
source "$(dirname "$0")/common.sh"
R=runs/detector/finetuned_yolov8m
python detection/train_yolo.py --project runs/detector --name finetuned_yolov8m -- model=runs/detector/base_yolov8m/weights/best.pt \
       data=outputs/detector_data/detector.yaml epochs=12 imgsz=1280 batch=8 optimizer=Adam lr0=0.002 warmup_epochs=0 \
       seed=0 deterministic=True workers="$WORKERS" save_period=2 plots=False
for S in val test; do
  python detection/predict_yolo.py --weights $R/weights/best.pt --split $S --imgsz 1280 --batch 16 --cls-map 0:2,1:3 --out $R/pred_$S.csv
done
python detection/predict_yolo.py --weights $R/weights/best.pt --list work/train_frames.txt --imgsz 1280 --batch 16 --cls-map 0:2,1:3 --out $R/pred_train.csv
echo "fine-tuned detector ready"
