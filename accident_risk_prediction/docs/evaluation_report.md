# Evaluation

*Rider-centric accident-risk prediction from helmet-camera video. All results
dated 2026-12-10, produced with the code at commit `c5b25a3` or later.*

This chapter evaluates the proposed model on hand-marked collision, near-miss
and loss-of-control events from helmet-camera videos. It covers:

- the data and evaluation protocol;
- six baselines and a set of ablations;
- paired significance tests;
- the archived four-class experiment that motivated the final three-class
  design.

Every decision threshold and model-selection choice is made on validation
data only. The test folds are used only for reporting.

---

## 1. Data

### 1.1 Videos and events

| Quantity | Value |
|---|---|
| Videos with usable windows | 172 |
| Total duration | 6.8 h |
| Videos with no event (safe riding only) | 71 |
| Marked events | 751 |
| — near miss | 631 (84 %) |
| — loss of control | 102 (14 %) |
| — collision | 18 (2 %) |
| Events with a scoreable lead-up in the test folds | 421 |

Each event is marked at one instant:

- **collision**: first contact;
- **near miss**: closest approach;
- **loss of control**: first frame of the skid or fall.

Intros, slow-motion replays and cuts are marked as *ignore* ranges and never
used.

Not every marked event can be scored in the anticipation evaluation
(Section 3.2). It needs windows inside the 6 s before it, and those windows
must not fall in an ignore range or in the excluded aftermath of an earlier
event. 421 events meet this. The 172 videos come from 192 that were marked
as done; the other 20 produced no usable windows.

### 1.2 Labelling rule

Frames are sampled at 5 fps. A **window** is 12 frames (2.4 s). Each window is
labelled by its **time-to-event (TTE)**: the time from its *last* frame to the
next marked event. The model therefore only ever sees footage from before the
moment it has to decide.

| TTE | Class |
|---|---|
| 0 – 1.5 s | **2 danger**: inside the rider's reaction time |
| 1.5 – 4.5 s | **1 caution**: conflict developing, still avoidable |
| 4.5 – 6 s | not used (ambiguous buffer) |
| ≥ 6 s, or no later event | **0 safe** |

The seconds after each event are excluded (5 s after a collision or loss of
control, 1 s after a near miss), because post-impact footage is not riding.
Risky windows are sampled every 2 frames. Safe windows are sampled every 12
frames, at most 40 per video.

The bins are shorter than car-based time-to-collision thresholds (about
2/4/6/8 s). Motorcycles in dense urban traffic ride with smaller gaps and can
swerve later.

### 1.3 Windows per class and fold

| Fold | Videos | Safe | Caution | Danger | Total |
|---|---|---|---|---|---|
| 0 | 34 | 614 | 385 | 253 | 1,252 |
| 1 | 36 | 642 | 331 | 214 | 1,187 |
| 2 | 34 | 556 | 464 | 313 | 1,333 |
| 3 | 33 | 672 | 632 | 402 | 1,706 |
| 4 | 35 | 634 | 412 | 260 | 1,306 |
| **Total** | **172** | **3,118 (46 %)** | **2,224 (33 %)** | **1,442 (21 %)** | **6,784** |

For the anticipation evaluation, every test video is scored densely: one
window per sampled frame. This covers 205 minutes of safe riding across the
five test folds.

---

## 2. Evaluation protocol

### 2.1 Cross-validation

Videos (not windows) are assigned to 5 folds, so overlapping windows from one
ride never end up on both sides of a split. In run *k*:

- **test** = fold *k*;
- **validation** = fold (*k*+1) mod 5;
- **training** = the remaining three folds.

Each configuration is trained with three seeds (42, 1, 2), giving
**15 runs per configuration**. Results are reported as mean ± standard
deviation over those 15 runs.

### 2.2 What is chosen on validation

| Choice | Rule |
|---|---|
| Checkpoint (epoch) | highest validation ROC-AUC |
| Class thresholds *t₁*, *t₂* | maximise validation macro-F1 over a grid 0.05–0.95, step 0.025 |
| Alarm threshold | highest threshold whose validation event recall is ≥ 0.8 |
| Model size and regularisation | d_model 64, dropout 0.4, learning rate 1e-4, checkpoint by AUC. Chosen over the first setting (d_model 128, dropout 0.2, lr 3e-4, checkpoint by F1) on validation metrics over 5 folds, in the 4-class phase. The first setting overfitted (best validation loss at epoch 1). Then fixed for all runs. |
| Looming baseline `min_height` | raised once from 0.04 to 0.08 of frame height, *before* any main-model result was looked at, and not changed afterwards |

The baselines go through **the same procedure**. They are trained on the same
three training folds, and their class and alarm thresholds are chosen on the
same validation fold. The test fold is never used to choose anything.

### 2.3 Decision rule

The model has an **ordinal head**: it outputs P(risk ≥ 1) and P(risk ≥ 2)
(kept monotone). The predicted class is found by climbing the boundaries while
P(risk ≥ *k*) ≥ *t_k*. The default rule uses *t_k* = 0.5. The tuned rule uses
the validation-chosen thresholds.

The **alarm score** is P(risk ≥ caution). An alarm is raised while the score
is above the alarm threshold.

### 2.4 Statistical testing

Each comparison pairs the reference model with another configuration on the
same (fold, seed) cell, giving 15 pairs. The deterministic looming baselines
have one result per fold, which is paired with each seed. For each metric the
tables report:

- the mean paired difference with a 95 % bootstrap confidence interval
  (10,000 resamples of the cells);
- the number of cells and folds won by the reference;
- a two-sided **Wilcoxon signed-rank** p-value, **Holm-corrected** across all
  comparisons of that metric.

Cells from the same fold share test videos, so they are not fully
independent. The confidence interval and the folds-won count are the more
conservative summaries. Seeds were added because with 5 folds alone the
smallest attainable Wilcoxon p-value is 0.0625.

---

## 3. Metrics

### 3.1 Window level (sampled test windows)

| Metric | Meaning |
|---|---|
| Macro-F1 | unweighted mean of per-class F1. **Primary metric.** |
| ROC-AUC | macro one-vs-rest AUC of the class probabilities; independent of thresholds |
| Accuracy | share of windows classified correctly |
| Risky recall | share of caution and danger windows predicted as not safe |
| Ordinal MAE | mean absolute class error (0 = exact, 2 = safe ↔ danger) |
| TTC MAE | mean absolute error of the predicted time-to-event, risky windows only |

### 3.2 Anticipation (dense scoring of whole test videos)

| Metric | Meaning |
|---|---|
| Event recall | share of events for which the alarm is raised at least once in the 6 s before the event |
| Mean TTA | mean *time-to-accident*: how many seconds before the event the alarm first rises (detected events only) |
| False alarms / min | alarm **onsets** per minute of safe riding |
| AP | average precision of the alarm score, risky vs safe windows |

False alarms count onsets, not alarm duration. An alarm that stays on through
a long safe stretch therefore counts once. This matters only at very low
thresholds (Figure 2).

---

## 4. Compared methods

### 4.1 Proposed model

The model has three input streams, all computed once per video and cached:

- **Object graph**: YOLO26m detector fine-tuned on a Bangladeshi road
  dataset (ODS_New, 17 classes), ByteTrack tracking, and the rider's own bike
  removed. Each tracked object is a node with position, head-motion-compensated
  velocity, looming rate, time-to-contact, distance and bearing to the rider.
  Edges carry proximity, relative velocity and pairwise TTC. A graph attention
  network (GATv2) encodes each frame.
- **Scene**: a frozen ViT-B/16 embedding of each frame.
- **Ego-motion**: camera motion from optical flow (translation, rotation,
  scale, flow magnitude, inlier ratio).

The streams are fused by a temporal Transformer and cross-attention. Two
heads produce the ordinal risk and a time-to-collision regression. The model
has **0.39 M trainable parameters**; the ViT is frozen.

Training:

- optimiser: AdamW (weight decay 0.01) with a cosine learning-rate schedule;
- batch size 32, up to 60 epochs, early stopping after 12 epochs without
  validation improvement;
- loss: class weights from inverse frequency, plus 0.5 × the smooth-L1
  time-to-collision loss;
- augmentation: horizontal flip.

### 4.2 Baselines

| Baseline | Description |
|---|---|
| Looming, fixed | non-learned rule. Time-to-contact τ = box height / growth rate of the box height, taking the smallest τ of any object within ±60° of straight ahead. The low τ must hold for 2 frames. Classes come from the bin edges (τ < 1.5 s danger, < 4.5 s caution). |
| Looming, tuned | the same rule with its two τ thresholds fitted on validation |
| Handcrafted (GBM) | gradient-boosted trees on summary statistics of the graph and ego-motion features |
| ViT + log. reg. | logistic regression on the mean ViT embedding of the window |
| ViT + GRU | a small GRU over the per-frame ViT embeddings |
| Majority | always predicts the most common training class (reported for reference) |

The looming rule is the standard non-learned collision cue. The other
baselines test whether a simpler learner on the *same* cached features is
enough.

---

## 5. Results

### 5.1 Main comparison

**Table 1.** Test results with validation-tuned thresholds. Mean ± std over
5 folds × 3 seeds. Anticipation metrics are reported for the methods scored
densely over whole videos.

| Method | Macro-F1 | ROC-AUC | Accuracy | Risky recall | Ordinal MAE ↓ |
|---|---|---|---|---|---|
| **Full model** | **0.453 ± 0.023** | **0.659 ± 0.015** | 0.487 ± 0.019 | **0.727 ± 0.084** | 0.612 ± 0.044 |
| Graph only | 0.450 ± 0.021 | 0.651 ± 0.035 | 0.483 ± 0.030 | 0.694 ± 0.085 | **0.609 ± 0.043** |
| No scene (no ViT) | 0.453 ± 0.032 | 0.650 ± 0.043 | 0.485 ± 0.033 | 0.689 ± 0.082 | 0.611 ± 0.048 |
| Handcrafted (GBM) | 0.446 ± 0.028 | 0.632 ± 0.029 | 0.485 ± 0.034 | 0.636 ± 0.069 | 0.632 ± 0.047 |
| Looming, tuned | 0.412 ± 0.028 | 0.600 ± 0.036 | 0.440 ± 0.040 | 0.679 ± 0.060 | 0.705 ± 0.072 |
| Looming, fixed | 0.411 ± 0.030 | 0.599 ± 0.036 | 0.435 ± 0.034 | 0.681 ± 0.059 | 0.745 ± 0.050 |
| ViT + GRU | 0.408 ± 0.043 | 0.627 ± 0.038 | **0.494 ± 0.028** | 0.443 ± 0.111 | 0.645 ± 0.040 |
| ViT + log. reg. | 0.390 ± 0.017 | 0.586 ± 0.029 | 0.443 ± 0.021 | 0.652 ± 0.068 | 0.685 ± 0.065 |
| Majority (seed 42, untuned) | 0.211 ± 0.017 | 0.500 | – | – | – |

**Table 2.** Anticipation on whole test videos, at the validation-chosen alarm
threshold.

| Method | Event recall | Mean TTA (s) | False alarms / min ↓ | AP |
|---|---|---|---|---|
| **Full model** | 0.812 ± 0.069 | 3.45 ± 0.32 | **5.48 ± 0.82** | 0.193 ± 0.052 |
| Graph only | 0.812 ± 0.076 | 3.26 ± 0.14 | 5.63 ± 1.38 | **0.211 ± 0.045** |
| No scene | 0.830 ± 0.075 | 3.24 ± 0.20 | 5.80 ± 1.46 | 0.208 ± 0.058 |
| Looming, fixed | 0.922 ± 0.042 | 3.70 ± 0.15 | 17.01 ± 0.81 | 0.151 ± 0.044 |
| Looming, tuned | 0.924 ± 0.045 | 3.67 ± 0.14 | 16.84 ± 0.53 | 0.150 ± 0.044 |

![Macro-F1 and ROC-AUC of all methods](figures/fig_f1_auc_comparison.png)

**Figure 1.** Macro-F1 and ROC-AUC, mean ± std over 15 runs, with thresholds
chosen on validation. Blue: proposed model and its ablations. Gray: baselines.

### 5.2 Anticipation trade-off

![Event recall vs false alarms](figures/fig_recall_vs_false_alarms.png)

**Figure 2.** Event recall against false alarms per minute for the full model
as its alarm threshold is swept from 0.05 to 0.95 (mean of 15 runs), with the
validation-chosen operating point and the two looming rules.

The looming rule's validation-chosen alarm threshold was 0.95 in all 15 runs.
That is the strictest value on the grid, and it still produced about
17 false alarms per minute. The rule cannot trade recall for fewer alarms,
because small detection jitter on distant objects keeps producing low τ
values.

At its operating point the model warns about 81 % of events, on average
3.5 s ahead, with **about one third of the looming rule's false-alarm rate**
(5.5 vs 17.0 per minute). The model's whole curve lies to the left of the
looming points. At an alarm threshold of 0.1 it still catches 95 % of events
with 6.0 false alarms per minute.

The curve bends back at the lowest threshold (0.05: recall 0.99,
5.0 false alarms/min). This is an artefact of counting onsets: the alarm stays
on almost continuously, so fewer separate onsets occur.

### 5.3 Significance

**Table 3.** Full model vs each alternative, with validation-tuned thresholds.
Δ > 0 means the full model is better (sign flipped for MAE and false alarms).
\* marks Holm-corrected p < 0.05. *Cells* = runs won out of 15; *folds* =
folds won out of 5.

| vs | Macro-F1 Δ [95 % CI] | p | AUC Δ [95 % CI] | p |
|---|---|---|---|---|
| Graph only | +0.003 [−0.015, +0.020] | 1.000 | +0.008 [−0.011, +0.027] | 0.842 |
| No scene | −0.000 [−0.020, +0.019] | 1.000 | +0.009 [−0.013, +0.030] | 0.842 |
| Handcrafted (GBM) | +0.007 [−0.013, +0.026] | 1.000 | **+0.027 [+0.011, +0.044]** | **0.022 \*** |
| ViT + GRU | **+0.045 [+0.024, +0.063]** | **0.016 \*** | **+0.033 [+0.014, +0.051]** | **0.022 \*** |
| Looming, tuned | **+0.041 [+0.020, +0.060]** | **0.016 \*** | **+0.059 [+0.039, +0.078]** | **0.003 \*** |
| Looming, fixed | **+0.042 [+0.020, +0.062]** | **0.017 \*** | **+0.060 [+0.039, +0.079]** | **0.003 \*** |
| ViT + log. reg. | **+0.063 [+0.052, +0.074]** | **0.0004 \*** | **+0.073 [+0.058, +0.090]** | **0.0004 \*** |

| vs | Risky recall Δ | p | Ordinal MAE Δ | p | AP Δ | p | False alarms/min Δ | p |
|---|---|---|---|---|---|---|---|---|
| Graph only | +0.033 | 1.000 | −0.003 | 1.000 | **−0.018** | **0.043 \*** | +0.15 | 0.820 |
| No scene | +0.037 | 1.000 | −0.001 | 1.000 | **−0.015** | **0.043 \*** | +0.32 | 0.820 |
| Handcrafted | **+0.091** | **0.038 \*** | +0.020 | 0.908 | – | – | – | – |
| ViT + GRU | **+0.284** | **0.001 \*** | +0.033 | 0.141 | – | – | – | – |
| Looming, tuned | +0.048 | 1.000 | **+0.093** | **0.021 \*** | **+0.042** | **0.0002 \*** | **+11.36** | **0.0002 \*** |
| Looming, fixed | +0.046 | 1.000 | **+0.133** | **0.001 \*** | **+0.042** | **0.0002 \*** | **+11.53** | **0.0002 \*** |
| ViT + log. reg. | **+0.075** | **0.038 \*** | **+0.073** | **0.009 \*** | – | – | – | – |

In summary:

- **ROC-AUC:** the full model is significantly better than every baseline.
- **Macro-F1:** significantly better than every baseline except the
  handcrafted GBM, where the difference (+0.007) is not significant.
- **Against the looming rule:** wins on AP and false alarms in 15 of 15
  runs, and has two thirds fewer false alarms.
- **Against its own ablations:** no significant difference in macro-F1, AUC
  or false alarms. The graph-only and no-scene variants have slightly but
  significantly *higher* anticipation AP (Section 5.5).

Full tables with cells and folds won: `runs/significance_tuned.md`.

### 5.4 Per-class behaviour

**Table 4.** Per-class results of the full model (tuned thresholds,
mean ± std over 15 runs).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Safe | 0.660 ± 0.048 | 0.580 ± 0.070 | 0.612 ± 0.030 |
| Caution | 0.375 ± 0.054 | 0.425 ± 0.094 | 0.393 ± 0.062 |
| Danger | 0.381 ± 0.059 | 0.370 ± 0.139 | 0.353 ± 0.049 |

![Confusion matrices of the full model](figures/fig_confusion_full.png)

**Figure 3.** Confusion matrices of the full model on test windows, pooled
over 15 runs and normalised per true class. Left: default rule. Right:
validation-tuned thresholds.

Under the default 0.5 rule the model almost never predicts *caution*
(F1 0.17). Its probability mass for caution windows splits between safe and
danger. The validation-chosen thresholds average *t₁* = 0.22 ± 0.12 and
*t₂* = 0.62 ± 0.18. This lowers the bar for leaving *safe* and raises the bar
for *danger*, so caution recall rises from 0.11 to 0.43.

Most remaining errors are between neighbouring classes. Only 13 % of safe
windows are called *danger*, and 20 % of danger windows are called *safe*.

### 5.5 Ablations: which input carries the signal

The three-class experiments compare the full model with two reduced inputs:

- **graph only**: object graph, no ViT scene embedding, no ego-motion;
- **no scene**: graph and ego-motion, no ViT.

Neither differs significantly from the full model in macro-F1, AUC, risky
recall or false alarms (Tables 1–3). Both have slightly higher anticipation
AP (+0.015 to +0.018, significant). The **object graph carries the
predictive signal**. Adding the frozen scene embedding does not improve
anticipation, and may add some noise to the dense alarm score.

A wider ablation was run on the archived four-class setup (Section 6), with
the same protocol and default 0.5 thresholds:

**Table 5.** Four-class ablation (macro-F1 and AUC, 15 runs each,
default thresholds).

| Variant | Macro-F1 | AUC | Δ F1 vs full (Holm p) |
|---|---|---|---|
| Full | 0.308 ± 0.014 | 0.628 ± 0.010 | – |
| No temporal Transformer | 0.304 ± 0.013 | 0.630 ± 0.015 | +0.004 (1.00) |
| Softmax head instead of ordinal | 0.303 ± 0.030 | 0.621 ± 0.021 | +0.005 (1.00) |
| No ego-motion | 0.298 ± 0.013 | 0.630 ± 0.017 | +0.010 (0.45) |
| Graph only | 0.295 ± 0.024 | 0.618 ± 0.031 | +0.013 (0.45) |
| No scene | 0.293 ± 0.020 | 0.618 ± 0.039 | +0.015 (0.20) |
| No graph | 0.291 ± 0.015 | 0.617 ± 0.018 | **+0.017 (0.002 \*)** |
| Scene only | 0.286 ± 0.017 | 0.616 ± 0.016 | **+0.022 (0.007 \*)** |

Removing the **graph** is the only single change that significantly hurts.
Removing ego-motion, the temporal Transformer or the scene stream does not.
The ordinal head and the softmax head perform alike. This is why the
three-class re-runs kept only the full model and the two graph-based
reductions.

### 5.6 Effect of threshold tuning

**Table 6.** Full model, default rule vs validation-tuned thresholds (same
checkpoints).

| | Macro-F1 | Caution F1 | Danger F1 | Risky recall | Event recall | False alarms / min |
|---|---|---|---|---|---|---|
| Default (all *t* = 0.5) | 0.404 ± 0.015 | 0.166 ± 0.043 | 0.399 ± 0.027 | 0.532 ± 0.108 | 0.750 ± 0.102 | 5.17 ± 1.17 |
| Tuned on validation | 0.453 ± 0.023 | 0.393 ± 0.062 | 0.353 ± 0.049 | 0.727 ± 0.084 | 0.812 ± 0.069 | 5.48 ± 0.82 |

Tuning on validation raises macro-F1 by about 0.05. The gain comes from the
caution class, at a small cost in danger F1. AUC and AP do not depend on
thresholds, so they are unchanged.

With the default rule, the handcrafted GBM was significantly better than the
model on macro-F1 (0.437 vs 0.404). That comparison was unfair to the model: the GBM's probabilities happened to
suit the 0.5 rule better, while the model's caution probabilities rarely
reached 0.5. Once both are given validation-tuned thresholds, the difference
disappears (Table 3).

### 5.7 Time-to-collision regression

On caution and danger windows, the predicted time-to-event has a mean
absolute error of **1.30 ± 0.12 s** (graph only 1.12 s, no scene 1.13 s).
The risky range is 0–4.5 s, so this is a coarse estimate. It is reported as
an auxiliary output, not a main result.

### 5.8 Computational cost

The fusion model has 0.39 M trainable parameters. On an RTX 3060 a forward
pass takes **4.6 ms for a single window**, or 0.18 ms per window in batches
of 32. Features are precomputed, so this excludes detection (YOLO26m at
15 fps), tracking, graph construction, ViT embedding and optical flow. The
end-to-end latency of the full pipeline on a live stream has not yet been
measured.

---

## 6. From four classes to three

The first version split the 1.5–4.5 s range into **slight** (3–4.5 s) and
**moderate** (1.5–3 s), giving four classes. With the same protocol (default
thresholds), the full model reached:

- macro-F1 0.308 ± 0.014 and AUC 0.628 ± 0.010;
- per-class F1: safe 0.65, slight 0.09, moderate 0.10, high 0.40.

The two middle classes were close to chance. A 1.5 s bin is close to the
precision of a hand-marked event time (one sampled frame = 0.2 s, plus human
marking error). A scene 2 s before a conflict and one 3.5 s before often look
the same.

These two classes were therefore merged into **caution**. Danger (formerly
*high*) is unchanged and still matches the rider's reaction time. The windows,
folds and danger labels are identical in both setups; only slight and
moderate were relabelled.

All four-class runs, baselines and significance tests are kept in
`runs/four_class/` and can be re-evaluated with `configs/config_4class.yaml`.

---

## 7. Discussion

1. **The learned model beats the standard collision cue.** The looming rule
   catches more events (92 %) but fires constantly: 17 false alarms per
   minute even at its strictest setting. The model gives comparable
   anticipation (81 % recall, 3.5 s average warning) with two thirds fewer
   false alarms. It is also significantly better on macro-F1, AUC and
   ordinal MAE; risky recall is not significantly different.

2. **Relational object features are what matter.** Across both class setups,
   models that keep the object graph perform alike, and removing the graph is
   the only change that significantly hurts. The frozen ViT scene embedding,
   ego-motion and the temporal Transformer add no measurable value. The
   handcrafted GBM on summary statistics of the *same* graph features is the
   strongest baseline. It matches the model's macro-F1 and is significantly
   behind only on AUC (−0.027) and risky recall (−0.09). The gain from the
   learned model is therefore real but moderate. Most of the information is
   in the per-object kinematic features, and the network adds a better
   ranking of risk.

3. **Absolute performance is modest.** An AUC of 0.66 and a macro-F1 of 0.45
   leave much room for improvement. 5.5 false alarms per minute (one every
   11 s) would not be acceptable in a deployed warning system. These results
   support the feasibility of anticipation from helmet video, not a
   deployable product.

4. **Threshold choice matters as much as architecture for the middle
   class.** With a 0.5 rule, *caution* is almost never predicted. Choosing
   thresholds on validation, for both the model and the baselines, is
   necessary for a fair comparison. The improvement it gives (+0.05 F1) is
   similar in size to the gap between model and baselines.

---

## 8. Limitations and threats to validity

- **No agreement measure.** Event times were marked by hand by the three
  team members and merged into one file. Label noise near the 1.5 s boundary directly limits
  danger-vs-caution accuracy. Inter-annotator agreement (median time
  difference, share of events found by both) has not been measured yet.
- **Event mix.** 84 % of events are near misses and only 18 are actual
  collisions, so results mainly describe near-miss anticipation. Results per
  event type, lighting and weather have not been broken down yet.
- **Dataset size.** 172 videos, 6.8 h, 421 scoreable events, from one
  country's urban traffic. The fold-to-fold standard deviations (e.g. ±0.07
  event recall) show that more data would tighten every estimate.
- **Correlated test cells.** The 15 runs per configuration share 5 test
  folds. The Wilcoxon p-values treat cells as independent and are therefore
  optimistic. The bootstrap intervals and folds-won counts are the safer
  evidence. Every result marked significant also has a 95 % interval that
  excludes zero and is won in at least 4 of the 5 folds.
- **Onset-based false-alarm metric.** It does not penalise long continuous
  alarms (Section 5.2). A complementary measure, the share of safe riding
  time under alarm, has not been computed.
- **Labels depend on time, not on what is visible.** Two windows 3 s before a
  near miss get the same label whether or not the hazard is already in view.
  This puts a ceiling on achievable accuracy.
- **No comparison with published accident-anticipation models.** Existing
  methods (e.g. DSA-style recurrent attention on dashcam data) assume a
  vehicle-mounted camera and car-based labels, and would need re-training on
  this data.
- **Latency.** Only the fusion model was timed. The detector, tracker and
  feature extraction were not timed on a live stream.

---

## 9. Reproducing these results

All commands run from `accident_risk_prediction/`.

```powershell
# model and ablations: 5 folds x seeds 42, 1, 2
python -m tools.run_experiments --config configs/config.yaml --only full graph_only no_scene
# thresholds chosen on validation, applied to test
python -m tools.tune_thresholds --config configs/config.yaml --only full graph_only no_scene
# baselines with the same protocol
foreach ($s in 42, 1, 2) { python -m tools.run_baselines --config configs/config.yaml --seed $s --tune }
# paired tests
python -m tools.significance --config configs/config.yaml --tuned
# figures in docs/figures/
python tools/report_figures.py
```

| Output | Content |
|---|---|
| `runs/summary_tuned.md` | Tables 1, 2, 4 |
| `runs/summary.md` | default-threshold results (Table 6) |
| `runs/significance_tuned.md` | Table 3, full version |
| `runs/baselines_tuned/` | baseline results and anticipation, per seed |
| `runs/<exp>/fold<k>_seed<s>/thresholds.json` | chosen thresholds per run |
| `runs/four_class/` | everything in Section 6 and Table 5 |
