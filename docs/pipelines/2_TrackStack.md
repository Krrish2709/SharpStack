# Pipeline II · TrackStack

**Test F1 66.86** (val 76.10) · DashCop 67.72 · ceiling of this front end 76.8 · run: `bash scripts/pipeline2_trackstack.sh`

![TrackStack](../figures/pipeline_II_TrackStack.png)

## Intuition
No classifier can fix a broken track. Fix the tracks first, then let many models vote and learn how much to trust each one.

## What changed from GraphTrack
1. **Tracker** (track set `union`): ByteTrack on the **union box** (motorcycle + all its riders), lost tracks kept for **120 frames**, match threshold **0.95** (a threshold on 1 − IoU, so boxes link even with little overlap), looser rider association (0.1). **Ceiling 63.2 → 76.8.**
2. **Filter:** tracks that never exceed 1% of the frame are dropped (`MIN_AREA=0.01`); DashCop's scorer ignores motorcycles under 1.4% anyway.
3. **Classifiers:** ConvNeXt instead of ResNet-50, 288 px crops, 25 models (see [MODELS.md](../MODELS.md)):
   - 11 base models trained on earlier tracks and re-run on `union`: ConvNeXt-T ×5, ConvNeXt-T with 16 frames ×2, ConvNeXt-T oversampling November-2021 videos ×1, ConvNeXt-S ×2, ConvNeXt-T + graph ×1;
   - 14 trained on `union`: ConvNeXt-T ×10, ConvNeXt-S ×2, ConvNeXt-T + graph ×2.
4. **Combiner** (`combiner/combiner.py --per_model`):
   s = σ( Σ_m w_m · logit(p_m) + Σ_k v_k f_k + b ), features f: detector rider count (max, mean, number and fraction of frames with ≥ 3), log track length, mean detection confidence, mean max / mean per-frame P(3+).
   Loss: class-balanced BCE + L2. Trained on validation tracks with 5 folds grouped by video (out-of-fold scores pick the operating point); refit on all validation tracks to score test.
5. **Decision:** s ≥ 0.70 and track ≥ 2 frames (chosen on validation).

## Result and what went wrong
- val 76.10, **test 66.86** (+17.5 over GraphTrack); 71 of 111 triple-riding test tracks found.
- **The detector became the bottleneck:** small, distant or partly hidden riders were missed; if the third rider has no box, nothing downstream can recover it.
- **Different test footage:** about 78% of test videos are from November 2021.
- **More models stopped helping:** adding classifiers raised validation but lowered test.

→ SharpStack fine-tunes the detector and combines fewer, stronger classifiers.
