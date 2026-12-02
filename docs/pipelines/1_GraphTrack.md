# Pipeline I · GraphTrack

**Test F1 49.32** (val 60.12) · DashCop 67.72 · ceiling of this front end 63.2 · run: `bash scripts/pipeline1_graphtrack.sh`

![GraphTrack](../figures/pipeline_I_GraphTrack.png)

## Intuition
DashCop decides one frame at a time: a track is flagged if any single frame shows three or more riders, and the other frames never get a say. A third rider is often visible in only a few frames, so we judge the **whole track at once** and let its frames share evidence through a graph.

## How it works
1. **Detect** riders and motorcycles with YOLOv8-m at 1280 px (`runs/detector/base_yolov8m`), confidence ≥ 0.2.
2. **Associate** each rider to the motorcycle it overlaps most (intersection / rider area ≥ 0.3).
3. **Track** the motorcycle box with ByteTrack (memory 30 frames, match 0.8) → track set `motorcycle`.
4. **Classify** each track with the TrackGNN (`classifier/model.py`, figure in [track_classifier.png](../figures/track_classifier.png)):
   - frame nodes (ResNet-50 features of the crop + box geometry) and rider nodes (RoIAlign features + box);
   - edges frame↔frame (relative time), rider↔frame, rider↔rider; 3 graph-attention layers (4 heads, d = 256)
     α_ij = softmax_j((W_q h_i)ᵀ(W_k h_j + W_e e_ij)/√d),  h_i ← LN(h_i + W_o Σ_j α_ij (W_v h_j + W′_e e_ij));
   - attention pooling β_t = softmax_t(wᵀh_t), track score p = σ(MLP(Σ_t β_t h_t)); auxiliary per-frame rider count (1/2/3+).
5. **Loss:** L = BCE(p, y) + 0.5 · CE(per-frame rider count); 30% triple-riding tracks per batch; AdamW lr 3e-4 (backbone ×0.1), one-cycle, 7 epochs.
6. **Decide:** score ≥ threshold and track ≥ L frames, both chosen on validation.

## What went wrong
- **Broken tracks.** Tracking only the motorcycle box lost the bike whenever riders covered it, so one motorcycle split into several short tracks. Even a perfect classifier on these tracks reaches only 63.2, below DashCop.
- **Weak backbone.** ResNet-50 struggled with small, overlapping riders; ConvNeXt without the graph scored 55–57 on the same tracks.
- **The graph added little;** without it, scores were about the same.
- **One model is noisy:** seeds 0 and 1 scored 49.3 and 46.8.

→ TrackStack fixes the tracks first, then combines many classifiers.
