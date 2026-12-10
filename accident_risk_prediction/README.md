# Rider-Centric Accident Risk Prediction from Helmet-POV Video

Predicts how close a motorcyclist is to a collision, from helmet-camera video.
For every moment of a ride the model outputs a risk level
(0 safe, 1 caution, 2 danger) and an estimated time-to-collision.

Labels come from **collision times marked in the videos**: each 2.4 s sequence
is labelled by how long after its last frame the collision happens, so the
model is trained to *predict*, not to recognise a crash in progress.

## How it works

```
video ──► frames (5 fps)
      ──► YOLO detections (15 fps) ──► remove rider's own bike ──► ByteTrack
      ──► camera-motion estimate (optical flow)        = ego-motion modality
      ──► rider-centric graph per frame (looming, distance, bearing, rider node)
      ──► frozen ViT embedding per frame               = scene modality
                         │  (all cached once per video)
                         ▼
   scene tokens ─┐
   graph tokens ─┼─► Temporal Transformer ─► cross-attention fusion ─► risk (ordinal) + TTC
   ego tokens   ─┘
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
```

`requirements-lock.txt` holds the exact versions used; `requirements.txt` the minimum versions.

## Workflow

All commands run from this folder. Everything is controlled by `configs/config.yaml`.

### 1. Mark collision times

```powershell
python -m tools.mark_collisions --config configs/config.yaml --videos data/raw_videos
```

Keys: `space` play/pause, `a`/`d` one frame, `j`/`l` one second, `c` collision,
`n` near-miss, `x` loss of control, `[` `]` ignore range, `u` undo, `s` done + next.

- **Collision**: first frame of contact. **Near-miss**: moment of closest approach.
  **Loss of control**: first frame of the skid / fall.
- Mark intros, slow-motion replays and cuts as **ignore ranges**.
- A video saved with no events is valid: all of it is "safe" riding. Include some.
- Prefer typing times? Use `--import-csv times.csv` (`video,time,type`).
- `--list` prints all marked times; `--export-csv` saves them.

### 2. Process the videos (once)

```powershell
python -m pipelines.build_video_cache --config configs/config.yaml --videos data/raw_videos
```

Writes `data/video_cache/<video>/` (frames, detections, tracks, graphs, ViT
embeddings, camera motion). Finished steps are skipped on re-runs. After
changing feature settings: `--steps graphs --force`.

Check what the detector keeps and removes (green = tracked, red = removed as
your own bike, yellow = rider region) and tune `ego_filter` / `ego_box` if needed:

```powershell
python -m tools.visualize_cache --config configs/config.yaml --video-id 12
```

### 3. Build the sequence list

```powershell
python -m tools.make_event_sequences --config configs/config.yaml
```

Writes `data/manifests/sequences.csv`. Re-run it any time you change the
time-to-event bins or mark more videos; it takes seconds. `--dry-run` only
prints the class counts.

| Label | Time before collision |
|---|---|
| 2 danger | 0 – 1.5 s |
| 1 caution | 1.5 – 4.5 s |
| skipped | 4.5 – 6 s |
| 0 safe | 6 s or more, or no collision ahead |

Class names and numbers come from the **order** of `event_labeling.bins` in the
config (least to most urgent; first bin = class 1). `heads.num_classes` must be
the number of bins + 1, or the script stops with an error.

**Why 3 classes.** The first setup had 4 (slight 3–4.5 s, moderate 1.5–3 s,
high 0–1.5 s). Slight and moderate were hard to tell apart: a 1.5 s bin is
only a few tenths of a second wider than the uncertainty of a hand-marked
collision time. They are merged into *caution*. *Danger* still matches the
rider's reaction time. The 4-class setup and all its results are kept for
reference (see "Archived 4-class setup" below).
### 4. Train and evaluate

```powershell
python train.py --config configs/config.yaml --fold 0 --seed 42                        # one run
python -m tools.run_experiments --config configs/config.yaml --only full graph_only no_scene
```

Folds are assigned **per video**: test = fold k, validation = fold k+1,
train = the rest. `run_experiments` runs every fold with seeds 42, 1 and 2
(15 runs per experiment). Each run writes `runs/<name>/fold<k>_seed<s>/` with
the config used, per-epoch `history.csv`, `best.pt`, test metrics,
per-sequence predictions, a confusion matrix and anticipation metrics.
`runs/summary.md` gives mean ± std for every experiment.

The checkpoint is the epoch with the best **validation AUC**
(`training.select_metric`: `auc`, `f1` or `loss`).

### 5. Tune decision thresholds on validation

```powershell
python -m tools.tune_thresholds --config configs/config.yaml --only full graph_only no_scene
```

The default rule predicts class k when P(risk ≥ k) ≥ 0.5. This step picks,
on the **validation** fold only:

- one threshold per class boundary, to maximise macro-F1;
- the alarm threshold: the highest one that still warns about ≥ 80 % of
  validation events (`--target-recall`).

The thresholds are then applied unchanged to test. Each run gets
`thresholds.json` and `metrics_test_tuned.json`; the table is
`runs/summary_tuned.md`. Validation predictions are created with
`evaluate.py --split val` if missing.

### 6. Baselines

```powershell
foreach ($s in 42, 1, 2) { python -m tools.run_baselines --config configs/config.yaml --seed $s --tune }
```

| Baseline | What it is |
|---|---|
| `majority` | always the most common training class |
| `tau_fixed` | looming rule: time-to-contact from box growth, bin edges as thresholds |
| `tau_tuned` | same rule, thresholds fit for macro-F1 (on validation with `--tune`) |
| `handcrafted` | gradient boosting on summary statistics of the graph and ego-motion features |
| `vit_logreg` | logistic regression on the mean ViT embedding |
| `vit_gru` | small GRU on the ViT embeddings |

`--tune` gives the baselines the same treatment as the model: train on the
training folds, pick thresholds and the alarm threshold on validation, report
test (`runs/baselines_tuned/seed<s>/`). Without `--tune`, results go to
`runs/baselines/seed<s>/`. The looming rule ignores boxes smaller than
`baselines.looming.min_height` (0.08 of frame height). This was raised once
from 0.04, before the model results were looked at, and not tuned after.

### 7. Significance tests

```powershell
python -m tools.significance --config configs/config.yaml --tuned
```

Compares `full` with every ablation and baseline over the 15 paired
(fold, seed) runs. It reports:

- the mean difference with a bootstrap 95 % confidence interval;
- how many runs and folds the model wins;
- a Wilcoxon signed-rank p-value, Holm-corrected.

Output: `runs/significance_tuned.md` (`runs/significance.md` without
`--tuned`). Seeds are needed because with 5 folds alone the smallest possible
p-value is 0.0625.

### 8. Use a trained model on a new video

```powershell
python inference.py --run runs/full/fold0_seed42 --video path\to\ride.mp4
python -m tools.play_risk --video path\to\ride.mp4 --risk outputs/<id>_risk.json
```

`play_risk` plays the video with the risk level, class probabilities, alarm
and a timeline. See [docs/risk_playback_guide.md](docs/risk_playback_guide.md).
`inference.py` uses `evaluation.alarm_threshold` from the config (0.5), not
the tuned value in the run's `thresholds.json`.
## Results (3 classes, thresholds tuned on validation)

These are means over 5 folds × 3 seeds, taken from `runs/summary_tuned.md` and
`runs/significance_tuned.md`.

| | macro-F1 | AUC | events warned | false alarms / min |
|---|---|---|---|---|
| **full model** | **0.453** | **0.659** | 0.81 | 5.5 |
| graph only | 0.450 | 0.651 | 0.81 | 5.6 |
| no scene (ViT) | 0.453 | 0.650 | 0.83 | 5.8 |
| handcrafted (GBM) | 0.446 | 0.632 | | |
| ViT + GRU | 0.408 | 0.627 | | |
| looming rule (tuned) | 0.412 | 0.600 | | ~17 |
| ViT + logistic reg. | 0.390 | 0.586 | | |

- **AUC:** the full model is significantly better than every baseline
  (Holm-corrected p < 0.05).
- **Macro-F1:** significantly better than every baseline except
  handcrafted, which is a tie.
- **Alarms:** about a third as many false alarms per minute as the looming
  rule, at comparable event recall.
- **Ablations:** removing the scene or using the graph alone changes nothing
  significant. The object graph carries the signal.

## Metrics

- **Sequence level**: accuracy, macro-F1, recall of risky classes, ordinal
  error (how many classes off), ROC-AUC, TTC error in seconds.
- **Anticipation** (model slid over whole test videos): share of collisions
  warned about in advance, mean time-to-accident (how early), false alarms
  per minute of safe riding, average precision.

## Detector

The pipeline uses **YOLO26x** (`weights/yolo26x.pt`), the most accurate COCO
detector Ultralytics provides. COCO has no rickshaw, CNG or easy-bike class.
A Bangladesh detector trained on the ODS_New dataset (17 classes) replaces it:

```powershell
python -m tools.detector.prepare_ods        # split ../ODS_New by video clip
python -m tools.detector.train_ods          # YOLO26m, then evaluation report
```

Settings are in `configs/detector_ods.yaml`. The report
(`runs/detector/ods_yolo26m/eval_test/report.md`) ends with the lines to paste
into `configs/config.yaml`. The full guide, including labelling your own
helmet frames, is in [docs/detector_guide.md](docs/detector_guide.md).

## Folder map

| Path | Purpose |
|---|---|
| `configs/config.yaml` | all settings (3 classes) |
| `configs/config_4class.yaml` | frozen 4-class setup, for reproducing the archived results |
| `tools/mark_collisions.py` | mark / list collision times |
| `pipelines/build_video_cache.py` | per-video processing |
| `tools/make_event_sequences.py` | collision times → sequence manifest |
| `features/graph_builder.py` | rider-centric graph features, ego-bike filter |
| `features/ego_motion.py` | camera-motion estimation |
| `models/full_model.py` | the model |
| `pipelines/training_pipeline.py` | training, evaluation, anticipation scoring |
| `tools/run_baselines.py`, `tools/run_experiments.py` | baselines, ablations, results table |
| `tools/tune_thresholds.py` | class and alarm thresholds chosen on validation |
| `tools/significance.py` | paired tests over folds × seeds |
| `tools/play_risk.py` | play a video with its predicted risk timeline |
| `tools/detector/prepare_ods.py`, `train_ods.py`, `evaluate_detector.py`, `configs/detector_ods.yaml` | Bangladesh detector trained on ODS_New |
| `tools/detector/` (other scripts), `configs/detector.yaml` | labelling your own helmet frames: sample, pre-label, merge, train |
| `tests/test_smoke.py` | quick checks: `python -m tests.test_smoke` |
| `legacy/` | the previous per-sequence pipeline and docs, for reference only |

## Archived 4-class setup

`configs/config_4class.yaml` (manifest `data/manifests/sequences_4class.csv`,
output folder `runs/four_class/`) holds the earlier 4-class setup and its
results. These include the default/regularised comparison, all ablations, the
softmax head, and the baselines with looming `min_height` 0.04 and 0.08.
All archived run configs point to the 4-class manifest, so
`evaluate.py --run runs/four_class/...` still reproduces them. In the 4-class
setup the full model reached macro-F1 0.308 and AUC 0.628.

## Legacy

`legacy/pre_upgrade_snapshot.zip` is a complete copy of the code before the
upgrade. The old hand-labelled sequences in `data/sequences/` and the old
checkpoints in `checkpoints/` only work with that code.
