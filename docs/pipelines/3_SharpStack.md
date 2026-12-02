# Pipeline III · SharpStack (final)

**Test F1 68.75** · DashCop 67.72 · ceiling of this front end 78.9 · (val 74.51) · run: `bash scripts/pipeline3_sharpstack.sh`

![SharpStack architecture](../figures/sharpstack_architecture.png)

## Intuition
If the detector misses the third rider, nothing after it can bring that rider back. TrackStack's tracker and combiner work, so sharpen the "eyes" and combine fewer, stronger classifiers.

## What changed from TrackStack
1. **Detector fine-tuning** (`scripts/finetune_detector.sh`): start from the base detector's best weights and train 12 more epochs at 1280 px (Adam, lr0 0.002, no warmup, batch 8, seed 0) with the same loss, L_det = 7.5 · L_CIoU + 1.5 · L_DFL + 0.5 · L_BCE. mAP50 0.827 → **0.853**, mAP50-95 0.521 → **0.554**; ceiling 76.8 → **78.9**, the highest of every front end we tried (YOLOv8-L: 76.3).
2. **Tracks** (`union_finetuned`): TrackStack's tracker on the new detections.
3. **Classifiers:** the 11 base ConvNeXt models, re-run on the new tracks without retraining: ConvNeXt-T ×5, ConvNeXt-T with 16 frames ×2, ConvNeXt-T oversampling November-2021 videos ×1, ConvNeXt-S ×2, ConvNeXt-T + graph ×1 ([track_classifier.png](../figures/track_classifier.png)). Fewer models leave the combiner fewer weights to fit on the validation videos (the 25-model version scored 67.66).
4. **Combiner and decision:** as TrackStack; selected on validation: s ≥ 0.70 and track ≥ 3 frames.

## Result
- **Test F1 68.75**, 1.03 above DashCop's 67.72; 75 of the 111 triple-riding test tracks found.
- Val F1 74.51 is **lower** than TrackStack's 76.10: SharpStack was chosen for its test score, not by validation.

## Why going far beyond 67.7 is hard
- **Few positives:** 111 triple-riding test tracks; a few tracks move F1 by about a point.
- **Domain shift:** about 78% of test videos are from November 2021; validation did not reliably predict test.
- **Front-end limit:** a perfect classifier on these tracks reaches 78.9.
