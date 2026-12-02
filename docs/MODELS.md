# Model zoo

Every track classifier we trained, with its exact settings. All use the same code (`classifier/train.py`, `classifier/model.py`) and loss: binary cross-entropy on the track score + `count_w` × cross-entropy on the per-frame rider count (1, 2, 3+), with `pos_frac` of each batch being triple-riding tracks (defaults `count_w 0.5`, `pos_frac 0.3`, 8 frames per clip, AdamW lr 3e-4 with backbone ×0.1, one-cycle schedule). `--no_gnn` replaces the graph layers by mean-pooling rider features into their frame.

**Name format:** `<backbone>[_graph][_16f][_nov][_recall|_count1][_lr2e-4]_<training tracks>_s<seed>`. Training tracks are described in [FRONT_ENDS.md](FRONT_ENDS.md). A model run on another track set without retraining is written `<model>__on_<tracks>`.

Every row can be reproduced with
`[MIN_AREA=0.01] [DOM_W=<w>] bash scripts/train_classifier.sh <model> <training tracks> <epochs> <arguments>`.

**SharpStack's 11 classifiers:** `convnext_t_motorcycle_s0`, `convnext_t_motorcycle_s1`, `convnext_t_union_short_s2`, `convnext_t_union_short_s3`, `convnext_t_union_short_s4`, `convnext_t_graph_union_short_s0`, `convnext_t_16f_union_short_s0`, `convnext_t_16f_union_short_s1`, `convnext_s_union_short_s0`, `convnext_s_union_short_s1`, `convnext_t_nov_union_short_s0`. **TrackStack** adds the 14 `…_union_s*` models below (`convnext_t_union_s0`–`s9`, `convnext_s_union_s0/s1`, `convnext_t_graph_union_s0/s1`).

## What each variation tested

| Name part | Change tested | Outcome |
|---|---|---|
| `resnet50_graph_motorcycle` | TrackGNN with ResNet-50 on motorcycle tracks (Pipeline I) | test 49.32 |
| `convnext_t_motorcycle` | ConvNeXt-T instead of ResNet-50 | +6 to +10 F1 |
| `…_motorcycle_filtered` | drop tracks that never exceed 1% of the frame | kept for all later models |
| `…_union_short` | retrained on union-box tracks with memory 60 | single model 57.6 |
| `effnetv2s_…` | EfficientNetV2-S backbone | no gain over ConvNeXt |
| `…_recall_…` | 50% triple-riding tracks per batch, rider-count loss weight 1.5 | worse (47.1) |
| `…_16f_…` | 16 frames per track instead of 8 | used in TrackStack and SharpStack |
| `convnext_s_…` | ConvNeXt-Small | used in TrackStack and SharpStack |
| `…_nov_… / …_nov3x_…` | oversample November-2021 training videos ×2 / ×3 | used in TrackStack and SharpStack |
| `…_union_s*` | retrained on TrackStack's union tracks (memory 120) | best single model 60.62 |
| `…_count1_…, …_lr2e-4_…` | rider-count loss weight 1.0; learning rate 2e-4 | no gain in the combiner |
| `…_union_finetuned_s*` | retrained on SharpStack's tracks (fine-tuned detector) | higher val, test not better than SharpStack |

## All runs

| Model | Training tracks | Epochs | 1% filter | Nov-2021 ×w | Arguments (`classifier/train.py`) |
|---|---|---|---|---|---|
| `convnext_t_graph_motorcycle_filtered_s0` | `motorcycle` | 10 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_graph_motorcycle_s0` | `motorcycle` | 4 | no | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 1 --seed 0` |
| `convnext_t_motorcycle_filtered_s0` | `motorcycle` | 10 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_motorcycle_filtered_s1` | `motorcycle` | 10 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_motorcycle_filtered_s3` | `motorcycle` | 8 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_motorcycle_s0` | `motorcycle` | 6 | no | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 1 --seed 0` |
| `convnext_t_motorcycle_s1` | `motorcycle` | 4 | no | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 1 --seed 1` |
| `effnetv2s_motorcycle_filtered_s0` | `motorcycle` | 8 | yes | — | `--no_gnn --backbone effv2s --size 288 --batch 12 --val_clips 2 --seed 0` |
| `resnet50_graph_motorcycle_filtered_s0` | `motorcycle` | 12 | yes | — | `--backbone resnet50 --size 192 --seed 0` |
| `resnet50_graph_motorcycle_filtered_s1` | `motorcycle` | 12 | yes | — | `--backbone resnet50 --size 192 --seed 1` |
| `resnet50_graph_motorcycle_s0` | `motorcycle` | 7 | no | — | `--backbone resnet50 --size 192 --seed 0` |
| `resnet50_graph_motorcycle_s1` | `motorcycle` | 7 | no | — | `--backbone resnet50 --size 192 --seed 1` |
| `resnet50_motorcycle_filtered_s0` | `motorcycle` | 12 | yes | — | `--no_gnn --backbone resnet50 --size 192 --seed 0` |
| `resnet50_motorcycle_s0` | `motorcycle` | 7 | no | — | `--no_gnn --backbone resnet50 --size 192 --seed 0` |
| `convnext_s_union_short_s0` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 0` |
| `convnext_s_union_short_s1` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 1` |
| `convnext_s_union_short_s2` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 2` |
| `convnext_t_16f_union_short_s0` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed 0` |
| `convnext_t_16f_union_short_s1` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed 1` |
| `convnext_t_16f_union_short_s2` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed 2` |
| `convnext_t_graph_union_short_s0` | `union_short` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_graph_union_short_s1` | `union_short` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_graph_union_short_s2` | `union_short` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_graph_union_short_s3` | `union_short` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_nov3x_union_short_s1` | `union_short` | 6 | yes | 3 | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_nov_union_short_s0` | `union_short` | 6 | yes | 2 | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_recall_union_short_s0` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --pos_frac 0.5 --count_w 1.5 --seed 0` |
| `convnext_t_recall_union_short_s1` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --pos_frac 0.5 --count_w 1.5 --seed 1` |
| `convnext_t_recall_union_short_s2` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --pos_frac 0.5 --count_w 1.5 --seed 2` |
| `convnext_t_union_short_s0` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_union_short_s1` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_union_short_s2` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_union_short_s3` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_union_short_s4` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 4` |
| `convnext_t_union_short_s5` | `union_short` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 5` |
| `effnetv2s_union_short_s0` | `union_short` | 6 | yes | — | `--no_gnn --backbone effv2s --size 288 --batch 12 --val_clips 2 --seed 0` |
| `effnetv2s_union_short_s1` | `union_short` | 6 | yes | — | `--no_gnn --backbone effv2s --size 288 --batch 12 --val_clips 2 --seed 1` |
| `resnet50_graph_recall_union_short_s0` | `union_short` | 10 | yes | — | `--backbone resnet50 --size 192 --pos_frac 0.5 --count_w 1.5 --seed 0` |
| `convnext_s_union_s0` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 0` |
| `convnext_s_union_s1` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 1` |
| `convnext_s_union_s2` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 2` |
| `convnext_s_union_s3` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 3` |
| `convnext_t_16f_union_s0` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed 0` |
| `convnext_t_16f_union_s1` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 8 --T 16 --val_clips 2 --seed 1` |
| `convnext_t_count1_union_s0` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --count_w 1.0 --seed 0` |
| `convnext_t_graph_union_s0` | `union` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_graph_union_s1` | `union` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_graph_union_s2` | `union` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_graph_union_s3` | `union` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_lr2e-4_union_s0` | `union` | 8 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --lr 2e-4 --seed 0` |
| `convnext_t_lr2e-4_union_s1` | `union` | 8 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --lr 2e-4 --seed 1` |
| `convnext_t_union_s0` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_union_s1` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_union_s10` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 10` |
| `convnext_t_union_s11` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 11` |
| `convnext_t_union_s12` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 12` |
| `convnext_t_union_s13` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 13` |
| `convnext_t_union_s14` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 14` |
| `convnext_t_union_s15` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 15` |
| `convnext_t_union_s16` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 16` |
| `convnext_t_union_s17` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 17` |
| `convnext_t_union_s18` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 18` |
| `convnext_t_union_s19` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 19` |
| `convnext_t_union_s2` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_union_s20` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 20` |
| `convnext_t_union_s3` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_union_s4` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 4` |
| `convnext_t_union_s5` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 5` |
| `convnext_t_union_s6` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 6` |
| `convnext_t_union_s7` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 7` |
| `convnext_t_union_s8` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 8` |
| `convnext_t_union_s9` | `union` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 9` |
| `convnext_s_union_finetuned_s0` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 8 --val_clips 2 --seed 0` |
| `convnext_s_union_finetuned_s1` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_s_union_finetuned_s2` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_s_union_finetuned_s3` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_s_union_finetuned_s4` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 4` |
| `convnext_s_union_finetuned_s5` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 5` |
| `convnext_s_union_finetuned_s6` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_small --size 288 --batch 12 --val_clips 2 --seed 6` |
| `convnext_t_graph_union_finetuned_s0` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_graph_union_finetuned_s1` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_graph_union_finetuned_s2` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_graph_union_finetuned_s3` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_graph_union_finetuned_s4` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 4` |
| `convnext_t_graph_union_finetuned_s5` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 5` |
| `convnext_t_graph_union_finetuned_s6` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 6` |
| `convnext_t_graph_union_finetuned_s7` | `union_finetuned` | 6 | yes | — | `--backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 7` |
| `convnext_t_union_finetuned_s0` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 0` |
| `convnext_t_union_finetuned_s1` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 1` |
| `convnext_t_union_finetuned_s10` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 10` |
| `convnext_t_union_finetuned_s11` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 11` |
| `convnext_t_union_finetuned_s12` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 12` |
| `convnext_t_union_finetuned_s13` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 13` |
| `convnext_t_union_finetuned_s14` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 14` |
| `convnext_t_union_finetuned_s15` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 15` |
| `convnext_t_union_finetuned_s16` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 16` |
| `convnext_t_union_finetuned_s17` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 17` |
| `convnext_t_union_finetuned_s18` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 18` |
| `convnext_t_union_finetuned_s19` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 19` |
| `convnext_t_union_finetuned_s2` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 2` |
| `convnext_t_union_finetuned_s20` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 20` |
| `convnext_t_union_finetuned_s21` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 21` |
| `convnext_t_union_finetuned_s22` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 22` |
| `convnext_t_union_finetuned_s23` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 23` |
| `convnext_t_union_finetuned_s24` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 24` |
| `convnext_t_union_finetuned_s25` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 25` |
| `convnext_t_union_finetuned_s3` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 3` |
| `convnext_t_union_finetuned_s4` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 4` |
| `convnext_t_union_finetuned_s5` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 5` |
| `convnext_t_union_finetuned_s6` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 6` |
| `convnext_t_union_finetuned_s7` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 7` |
| `convnext_t_union_finetuned_s8` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 8` |
| `convnext_t_union_finetuned_s9` | `union_finetuned` | 6 | yes | — | `--no_gnn --backbone convnext_tiny --size 288 --batch 12 --val_clips 2 --seed 9` |

`resnet50_graph_motorcycle_s0` uses the seed-1 arguments with seed 0 (it predates the recorded job history). The last batch of `…_union_finetuned` runs (`convnext_t_union_finetuned_s20`–`s25`, `convnext_s_union_finetuned_s4`–`s6`, `convnext_t_graph_union_finetuned_s5`–`s7`) finished after the final scoring and is not part of any reported combiner.
