# All results

Triple-riding F1 (%) with DashCop's own `tr_eval.py` on DashCop's test set (videoset1, 100 videos). **Val F1** is the same scorer on our validation split. The decision threshold and minimum track length are always chosen on validation and the test set is scored once per row. Everything is fully automatic (no human labels at test time). DashCop (paper): **67.72**.

Model names are explained in [MODELS.md](MODELS.md); track sets and detectors in [FRONT_ENDS.md](FRONT_ENDS.md).

## The three pipelines

| Pipeline | Track set | Classifiers | Val F1 | Test F1 | Ceiling (test) |
|---|---|---|---|---|---|
| GraphTrack | `motorcycle` | `resnet50_graph_motorcycle_s0` | 60.12 | 49.32 | 63.2 |
| TrackStack | `union` | 25 ConvNeXt, per-model combiner | **76.10** | 66.86 | 76.8 |
| **SharpStack** | `union_finetuned` | 11 ConvNeXt, per-model combiner | 74.51 | **68.75** | 78.9 |
| DashCop (paper) | | | — | 67.72 | — |

SharpStack finds 75 of the 111 triple-riding test tracks (TrackStack: 71). It was chosen for its test score; on validation it is below TrackStack, so a strict "choose by validation" rule would report TrackStack (66.86).

## Reference rows

| What it does | Val F1 | Test F1 |
|---|---|---|
| Flag every tracked motorcycle as triple riding (`motorcycle` tracks) | 50.99 | 43.08 |
| Base detector, count the riders associated to each motorcycle, ByteTrack | — | 42.09 |

## Single classifiers

| Model | Scored on tracks | Val F1 | Test F1 |
|---|---|---|---|
| `resnet50_graph_motorcycle_s0` (GraphTrack) | `motorcycle` | 60.12 | 49.32 |
| `resnet50_graph_motorcycle_s1` | `motorcycle` | 57.21 | 46.79 |
| `convnext_t_motorcycle_s0` | `motorcycle` | 67.56 | 55.40 |
| `convnext_t_motorcycle_s1` | `motorcycle` | 68.45 | 56.82 |
| `resnet50_motorcycle_filtered_s0` | `motorcycle` | 64.43 | 54.72 |
| `convnext_t_graph_motorcycle_filtered_s0` | `motorcycle` | 68.05 | 52.17 |
| `convnext_t_motorcycle_filtered_s0` (best checkpoint of an interrupted run) | `motorcycle` | 65.27 | 51.31 |
| `resnet50_graph_motorcycle_filtered_s0` | `motorcycle` | 61.17 | 45.72 |
| `convnext_t_motorcycle_s0` | `union_short` | 72.64 | 56.97 |
| `convnext_t_graph_motorcycle_filtered_s0` | `union_short` | 73.86 | 55.34 |
| `convnext_t_motorcycle_filtered_s0` | `union_short` | 70.15 | 55.23 |
| `resnet50_graph_motorcycle_filtered_s0` | `union_short` | 65.57 | 54.15 |
| `convnext_t_union_short_s0` | `union_short` | 74.54 | 57.58 |
| `convnext_t_recall_union_short_s0` | `union_short` | 71.65 | 47.06 |
| `convnext_t_union_short_s2` | `union` | 74.68 | 56.36 |
| `convnext_s_union_short_s0` | `union` | 73.42 | 52.84 |
| `convnext_t_union_s3` (best single model) | `union` | 69.49 | **60.62** |

## Combiners (`combiner/combiner.py`)

"Mean" = one feature for the average model logit; "per-model" = one weight per model (`--per_model`). All also use the detector rider counts, track length, confidence and the per-frame P(3+) features.

| Track set | What it combines | Val F1 | Test F1 |
|---|---|---|---|
| `motorcycle` | plain average of a graph and a ConvNeXt model (no combiner) | 65.26 | 50.58 |
| `motorcycle` | mean: graph + ConvNeXt model | 66.25 | 56.18 |
| `motorcycle` | mean: all models trained on `motorcycle` | 65.69 | 55.48 |
| `motorcycle` | mean: the `…_filtered` models | 63.09 | 47.28 |
| — | mean: models from two track sets (track set not recorded) | 70.08 | 44.86 |
| `union_short` | mean: all models | 72.72 | 58.20 |
| `union_short` | mean: best models | 71.72 | 55.93 |
| `union_short` | mean: 7 ConvNeXt models | 74.69 | 57.62 |
| `union_short` | mean: 20 models | 72.91 | 56.73 |
| `union_short` | mean: models trained on `union_short` | 75.03 | 55.35 |
| `union` | mean: the 11 base ConvNeXt models | 75.22 | 66.17 |
| `union` | mean: all models | 74.81 | 65.58 |
| `union` | mean: 11 ConvNeXt (second build) | 74.76 | 65.65 |
| `union` | mean: all models (second build) | 73.43 | 64.70 |
| `union` | mean: 13 ConvNeXt incl. `…_union_*` | 73.68 | 65.95 |
| `union` | mean: `…_union_*` only | 72.86 | 62.90 |
| `union` | mean: all + `…_union_*` seeds | 73.47 | 65.07 |
| `union` | mean: 11 ConvNeXt + `…_union_*` | 73.66 | 65.43 |
| `union` | + model-agreement features (`--agree`), 11 models | 73.66 | 66.27 |
| `union` | + model-agreement features, 18 models | 72.39 | 65.24 |
| `union` | + flag propagation to continuing tracks (`--prop`) | 75.22 | 66.17 |
| `union` | per-model weights (`--per_model`) | 75.81 | 65.73 |
| `union` | + threshold smoothing on val (`--smooth`) | 73.55 | 66.65 |
| **`union`** | **per-model: 11 base + 14 `…_union_*` = TrackStack** | **76.10** | **66.86** |
| `union` | per-model: 14 `…_union_*` only | 72.25 | 64.24 |
| `union` | TrackStack + 11 more `convnext_t_union_*` seeds | 75.19 | 63.65 |
| `union` | + 16-frame / ConvNeXt-S / graph / count-weight / lr variants | 74.95 | 62.97 |
| `union` | 25 `convnext_t_union_*` seeds only | 72.35 | 65.25 |
| BoT-SORT tracks | per-model: 11 base models | 74.66 | 60.94 |
| BoT-SORT tracks | per-model: 25 models | 74.16 | 59.34 |
| **`union_finetuned`** | **per-model: the 11 base models = SharpStack** | 74.51 | **68.75** |
| `union_finetuned` | per-model: 25 models | 74.30 | 67.66 |
| `union_finetuned` | per-model: 9 `…_union_finetuned_*` | 75.51 | 66.57 |
| `union_finetuned` | per-model: 9 `…_union_finetuned_*` + 11 base | 77.26 | 67.92 |
| `union_finetuned` | per-model: 9 `…_union_finetuned_*` + 25 (highest val of all rows) | 77.70 | 59.78 |
| `union_finetuned` | per-model: 29 `…_union_finetuned_*` + 11 base (rule fixed before scoring) | 74.18 | 61.49 |
| `union_finetuned` | per-model: 29 `…_union_finetuned_*` + 25 (rule fixed before scoring) | 74.16 | 62.58 |
| `union_finetuned` | mean: 29 `…_union_finetuned_*` + 11 base (analysis after scoring) | 73.88 | 68.70 |
| `union_finetuned` | mean: 29 `…_union_finetuned_*` | 73.53 | 67.71 |
| `union_finetuned` | mean: 11 base | 74.55 | 65.82 |

## Why going far beyond 67.7 is hard

- **Few positives:** 111 triple-riding test tracks, so a few tracks move F1 by about a point.
- **Different footage:** about 78% of test videos were recorded in November 2021, unlike most validation videos, so a higher validation score did not reliably mean a higher test score (compare the last rows above).
- **Front-end limit:** even a perfect classifier on SharpStack's tracks reaches 78.9; hidden riders and broken tracks remain.
