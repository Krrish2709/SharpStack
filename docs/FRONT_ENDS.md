# Detectors and track sets

## Detectors

| Run (`runs/detector/…`) | Starts from | Epochs | Settings | mAP50 / mAP50-95 (val) | Used by |
|---|---|---|---|---|---|
| `base_yolov8m` | `yolov8m.pt` (COCO) | 7 | 1280 px, Adam, lr0 0.01, warmup 3, batch 8, seed 0 | 0.827 / 0.521 | GraphTrack, TrackStack |
| `finetuned_yolov8m` | `base_yolov8m/weights/best.pt` | +12 | 1280 px, Adam, lr0 0.002, no warmup, batch 8, seed 0 | **0.853 / 0.554** | **SharpStack** |
| YOLOv8-L (tested) | `yolov8l.pt` (COCO) | 8 | 1280 px, Adam, lr0 0.01, warmup 3, batch 8, seed 0 | 0.827 / 0.524 | not used (lower ceiling) |

All are trained on `outputs/detector_data` (riders + motorcycles, every 4th labelled training frame) with the standard Ultralytics loss: L_det = 7.5 · L_CIoU + 1.5 · L_DFL + 0.5 · L_BCE.

## Track sets

A track set is the output of `tracking/build_tracks.py` (detections → rider–motorcycle instances → tracks → crops) in `work/tracks/<name>`, built with `bash scripts/build_tracks.sh <name> <options>`. Defaults: detector confidence 0.2, association threshold 0.3, ByteTrack on the motorcycle box, memory 30 frames, match threshold 0.8, 288 px crops.

| Name | Options | Used by | Ceiling val / test |
|---|---|---|---|
| `motorcycle` | defaults | **GraphTrack**; training tracks of `…_motorcycle_*` models | 74.94 / 63.23 |
| `union_short` | `--track_on union --buffer 60 --tau 0.1 --match 0.9` | training tracks of `…_union_short_*` models | 85.18 / 71.59 |
| `union` | `--track_on union --tau 0.1 --buffer 120 --match 0.95` | **TrackStack**; training tracks of `…_union_*` models | 86.64 / 76.79 |
| `union_finetuned` | `union` options + `--det runs/detector/finetuned_yolov8m` | **SharpStack** | 83.18 / **78.92** |

- `--track_on union` tracks the union box (motorcycle + all its riders) instead of the motorcycle box.
- `--match` is ByteTrack's threshold on 1 − IoU, so a **larger** value links boxes with **less** overlap.
- `--tau` is the rider → motorcycle association threshold (intersection over rider area); 0.1 is looser than 0.3.
- Training tracks are labelled by Hungarian matching (IoU ≥ 0.3) to the ground-truth rider–motorcycle instances. Test tracks are only ever scored by DashCop's evaluation script.

## Ceilings of other front ends we tried (`bash scripts/ceiling.sh <name> <options>`)

Ceiling = test F1 of a perfect classifier (true labels as track scores) on that front end's tracks.

| Front end | Val | Test |
|---|---|---|
| union box, memory 60 | 83.01 | 66.65 |
| match 0.9 | 81.91 | 68.51 |
| detector confidence 0.15 | 83.18 | 69.90 |
| confidence 0.10, memory 90 | 82.29 | 71.09 |
| memory 90 | 85.64 | 72.84 |
| match 0.95 | 86.16 | 75.16 |
| memory 120, match 0.98 | 85.83 | 75.78 |
| memory 200, match 0.97 | 85.27 | 78.13 |
| memory 300, match 0.99 | 85.12 | 77.87 |
| BoT-SORT (`--tracker botsort`), `union` settings | 86.74 | 72.37 |
| BoT-SORT, memory 200 | 87.27 | 72.91 |
| YOLOv8-L detector + `union` settings | 83.86 | 76.25 |
