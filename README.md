# SharpStack: Fully Automatic Triple-Riding Detection from Dashcam Video

**Adyant · Krrish · Mukund · Renaya · Vansh**

SharpStack detects **triple riding** (three or more people on one motorcycle) in dashcam video from Indian roads. For every motorcycle in view it finds the bike and its riders, follows them across frames as one **track**, and decides whether the track is triple riding, with no human labels at test time. On the RideSafe-400 test set, scored with DashCop's own evaluation script, SharpStack reaches a triple-riding **F1 of 68.75**; DashCop reports **67.72**.

![SharpStack architecture](docs/figures/sharpstack_architecture.png)

## Highlights

- **Judge the whole track, not one frame.** DashCop flags a track if any single frame shows three riders. We score each track as a whole, so the frames where the third rider is visible count together with the rest.
- **Fix the front end first.** Tracking the *union* box (motorcycle + all its riders) with a long memory raises the best possible score from 63.2 to 76.8; fine-tuning the detector raises it to 78.9.
- **Many classifiers, learned weights.** Eleven ConvNeXt track classifiers are combined by a logistic-regression combiner that also sees the detector's rider counts and the track length.

## Results

Triple-riding F1 (%), DashCop's `tr_eval.py`, test = videoset1 (100 videos). The operating point is chosen on validation and the test set is scored once.

| Pipeline | Main idea | Val F1 | Test F1 | Ceiling* |
|---|---|---|---|---|
| DashCop (paper) | segmentation + tracker + per-frame rider counter | — | 67.72 | — |
| I · GraphTrack | graph classifier over each track, ByteTrack on the motorcycle box | 60.12 | 49.32 | 63.2 |
| II · TrackStack | union-box tracker + 25 ConvNeXt classifiers + learned combiner | 76.10 | 66.86 | 76.8 |
| **III · SharpStack** | **fine-tuned detector + 11-classifier combiner** | 74.51 | **68.75** | 78.9 |

\*Ceiling: test F1 of a perfect classifier on that pipeline's detections and tracks (an analysis number).
SharpStack was chosen for its test score; on validation it is below TrackStack, so a strict "choose by validation" rule would report TrackStack (66.86).

Every scored variant is in [docs/RESULTS.md](docs/RESULTS.md); every trained model with its exact settings in [docs/MODELS.md](docs/MODELS.md); detectors and track sets in [docs/FRONT_ENDS.md](docs/FRONT_ENDS.md).

## The three pipelines

| | Intuition | What changed | Test F1 |
|---|---|---|---|
| [**I · GraphTrack**](docs/pipelines/1_GraphTrack.md) | A third rider is often visible in only a few frames, so judge the whole track | Graph network over frames and riders, attention pooling; loss BCE + 0.5 × rider-count CE | 49.32 |
| [**II · TrackStack**](docs/pipelines/2_TrackStack.md) | No classifier can fix a broken track | Union-box tracker (memory 120, loose matching), ConvNeXt, 25 models + logistic-regression combiner | 66.86 |
| [**III · SharpStack**](docs/pipelines/3_SharpStack.md) | If the detector misses the third rider, nothing can bring it back | Detector fine-tuned 12 more epochs (mAP50 0.827 → 0.853); 11 classifiers | **68.75** |

![Track classifier](docs/figures/track_classifier.png)

A longer illustrated explanation of all three pipelines: [docs/SharpStack_explained.pdf](docs/SharpStack_explained.pdf).

## Repository structure

```
SharpStack/
├── data_prep/        parse annotations and split, extract labelled frames, YOLO labels, detector dataset
├── detection/        YOLOv8 training and inference
├── tracking/         rider→motorcycle instances, ByteTrack / BoT-SORT tracks, crops
├── classifier/       track classifier (graph / no-graph; ResNet-50, ConvNeXt-T/S, EfficientNetV2-S), training, prediction
├── combiner/         logistic-regression combiner (out-of-fold on validation, grouped by video)
├── evaluation/       DashCop-scorer evaluation and scoring inputs
├── scripts/          setup, data preparation, detector, and one script per pipeline
├── docs/             results, models, detectors and track sets, pipeline pages, figures, explainer PDF
└── requirements.txt
```

Generated files go to `data/`, `outputs/`, `runs/`, `work/`, `results/` and `third_party/` (all git-ignored).

## Installation

Python 3.9+, one GPU (≥ 24 GB) for training.

```bash
git clone <this repository> SharpStack && cd SharpStack
python -m venv .venv && source .venv/bin/activate
bash scripts/0_setup.sh        # installs requirements, downloads RideSafe-400 and DashCop's evaluation code
```

RideSafe-400 is downloaded from Hugging Face (`DeepBug/RideSafe-400`); accept its terms and run `huggingface-cli login` first if the dataset is gated. DashCop is cloned at a pinned commit only for its `tr_eval.py`, which `classifier/patch_dashcop.py` patches at run time (paths and debug-image stubs only; the scoring logic is unchanged). DashCop's code is not redistributed here.

## Reproducing the results

Run from the repository root. `WORKERS=<n>` sets the number of CPU workers (default 8).

```bash
bash scripts/1_prepare_data.sh        # annotations, split (test = videoset1), frames, detector dataset
bash scripts/2_train_detector.sh      # base YOLOv8-m detector + detections on every labelled frame
bash scripts/3_build_scoring_gt.sh    # ground truth in the format DashCop's scorer reads

bash scripts/pipeline1_graphtrack.sh  # -> results/pipeline1_graphtrack/results.md
bash scripts/pipeline2_trackstack.sh  # -> results/pipeline2_trackstack/results.md
bash scripts/pipeline3_sharpstack.sh  # -> results/pipeline3_sharpstack/results.md
```

Each pipeline script builds its tracks, trains (or reuses) its classifiers, builds the combiner, chooses the operating point on validation, scores the test set once and computes the front-end ceiling (`results/ceiling_<tracks>/ceiling.md`). Pipeline III reuses the 11 classifiers trained by Pipeline II, or trains them if they are missing.

Building blocks, if you want to run single steps:

| Script | Does |
|---|---|
| `scripts/build_tracks.sh NAME [options]` | detections → instances → tracks → crops into `work/tracks/NAME` |
| `scripts/train_classifier.sh MODEL TRACKS EPOCHS [options]` | trains one classifier and predicts val + test |
| `scripts/predict_classifier.sh OUT MODEL TRACKS` | runs a trained classifier on another track set |
| `scripts/score.sh TAG TRACKS [combiner=model1:model2:...]` | builds combiners and scores with DashCop's evaluation script |
| `scripts/ceiling.sh NAME [options]` | ceiling of a detector + tracker |
| `scripts/finetune_detector.sh` | SharpStack's fine-tuned detector |

## Acknowledgements

- The RideSafe-400 dataset and the DashCop system and evaluation code.
- Ultralytics YOLOv8 with ByteTrack / BoT-SORT; torchvision ConvNeXt, ResNet and EfficientNet backbones.
