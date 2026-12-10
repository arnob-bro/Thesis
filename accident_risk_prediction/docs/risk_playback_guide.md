# Risk playback viewer (`tools/play_risk.py`)

Plays a ride video with the trained model's risk prediction drawn on top, in sync
with the video, so you can watch the risk assessment "as it happens". It can also
write an annotated MP4 for presentations and the thesis defence.

---

## 1. How to use it

### Step 1: run inference on the video

The viewer does **not** run the model itself. First produce the risk timeline:

```powershell
python inference.py --run runs/full/fold0_seed0 --video data/raw_videos/test/12.mp4
```

This processes the video (frames, detection, tracking, ego-motion, graphs, ViT),
runs the model on every window and writes:

| File | Content |
|---|---|
| `outputs/<id>_risk.json` | risk class, class probabilities, alarm score, alarm flag and predicted time-to-event for every 0.2 s of the video |
| `outputs/<id>_risk.png` | static risk-over-time plot |

`<id>` is the video id made from the file name (for example `12`).

Processing takes a while (it is the same work as building the training cache).
Videos already in the cache (`cfg.paths.video_cache`) are not reprocessed.

### Step 2: play it back

```powershell
python -m tools.play_risk --video data/raw_videos/test/12.mp4 --risk outputs/12_risk.json
```

With the marked collision times shown as ground truth:

```powershell
python -m tools.play_risk --video data/raw_videos/test/12.mp4 --risk outputs/12_risk.json --events data/annotations/collision_events.json
```

Save an annotated video instead of opening a window:

```powershell
python -m tools.play_risk --video data/raw_videos/test/12.mp4 --risk outputs/12_risk.json --events data/annotations/collision_events.json --save demo_12.mp4
```

### Options

| Option | Meaning |
|---|---|
| `--video` | the original video file (required) |
| `--risk` | the `<id>_risk.json` written by `inference.py` (required) |
| `--events` | `collision_events.json`; adds the marked events (ground truth) to the timeline and a countdown to the next event |
| `--save out.mp4` | write an annotated video at the source fps instead of playing |
| `--speed` | starting playback speed (default 1.0) |

### Player keys

The keys are the same as in `tools/mark_collisions.py`:

| Key | Action |
|---|---|
| `space` | play / pause |
| `d` / `a` | +1 / -1 frame |
| `l` / `j` | +1 s / -1 s |
| `L` / `J` | +10 s / -10 s |
| `+` / `-` | double / halve playback speed (0.125x to 8x) |
| click on timeline strip | jump to that time |
| `q` / `Esc` | quit |

When the video ends, playback pauses; seek back to continue.

---

## 2. What is on screen

**Top-left panel**
- `RISK: SAFE / CAUTION / DANGER`: predicted class, coloured
  green / orange / red. (Older 4-class outputs show SAFE / SLIGHT / MODERATE / HIGH
  in green / yellow / orange / red.)
- `pred. time to event`: the model's time-to-collision estimate. It is shown
  only when the predicted class is not safe.
- One bar per class: its probability.
- `warming up...`: shown before the first prediction exists. A prediction needs a
  full window of `sequence.length` sampled frames (12 frames at 5 fps = 2.4 s).

**Alarm**
- A flashing red border and the word `ALARM` appear when
  `alarm_score >= evaluation.alarm_threshold` (0.5 in `configs/config.yaml`). This is not the validation-tuned
  alarm threshold in the run's `thresholds.json` (about 0.4 for `full`).
  The alarm score is P(risk >= `evaluation.alarm_class`), i.e. P(caution or worse)
  with the default `alarm_class: 1`.

**Bottom-left**: current time / total time, playback speed, `PAUSED`.

**Bottom-right** (only with `--events`): `GT <type> in X s`, the countdown to the
next marked event. Compare it with when the alarm started to see the model's
warning lead time.

**Timeline strip** (below the video), covering the whole video:
- Coloured bars: predicted risk level over time (taller and redder = higher risk).
- White line: alarm score (bottom = 0, top = 1).
- Vertical ticks with triangles: marked events (red = collision,
  yellow = near miss, purple = loss of control).
- White vertical cursor: current position.

---

## 3. How it is made

### Why playback of precomputed predictions is still "real time"

The model is **causal**. Each prediction at time *t* is computed from the window
of sampled frames that **ends** at *t* (`start = end - sequence.length + 1`), so
it never uses frames after *t*. `inference.py` computes one prediction for every
window end, and the viewer, at video time *t*, shows the latest prediction whose
`time_s <= t`:

```python
i = bisect.bisect_right(times, t + 1e-6) - 1     # prediction_at()
```

So what you see at each moment is exactly what the model would have output at
that moment if it were running live. Precomputing only removes the compute delay.
The predictions themselves are the same.

**One caveat to state in the thesis:** tracking removes tracks shorter than
`tracking.min_track_length` (`filter_short_tracks` in
`pipelines/build_video_cache.py`) using the whole video. A live system cannot
know yet whether a new track will turn out short. The effect is small (3 dense
frames = 0.2 s), but strictly speaking it is the one non-causal step.

Predictions are made at the sampling rate (`frame_extraction.frame_rate`, 5 fps),
so the overlay updates every 0.2 s while the video plays at its own fps.

### Structure of the script

| Function | Role |
|---|---|
| `load_timeline` | reads `<id>_risk.json`, sorts by time |
| `load_gt` | reads the video's events from `collision_events.json` (optional) |
| `prediction_at` | causal lookup of the prediction for time *t* (see above) |
| `build_strip` | draws the whole-video timeline strip once at start-up |
| `draw_overlay` | draws the panel, alarm, countdown and status on one frame |
| `compose` | resizes the frame (max width 1280 px), draws the overlay, adds the strip with the cursor |
| `main` | either the `--save` loop (every frame, written with `cv2.VideoWriter`) or the interactive player |

### Interactive player timing

The player keeps to wall-clock time rather than "one frame per loop":

```
target_frame = (t_video_at_last_reset + (now - t_wall_at_last_reset) * speed) * fps
```

If drawing is slower than the video, skipped frames are only `grab()`bed (not
decoded) and the next shown frame is `read()`. The video therefore never drifts
behind real time, even at 4x or 8x. Pausing, seeking and changing speed reset the
reference point.

The alarm flash is timed by **video** time (`int(t * 4) % 2`), so the flash is
the same in the player and in saved videos.

### Input format

`<id>_risk.json` as written by `inference.py`:

```json
{
  "video": "12.mp4",
  "fps": 5.0,
  "timeline": [
    {"time_s": 2.2, "risk_level": 1,
     "probabilities": [0.31, 0.45, 0.17, 0.07],
     "alarm_score": 0.69, "alarm": true, "ttc_pred_s": 3.4},
    ...
  ]
}
```

Any file in this format can be played. A baseline (for example the looming rule)
can be visualised the same way if it writes this format.

---

## 4. Limitations

- **Not a live system.** The model output is precomputed. To claim on-device
  real-time operation, the pipeline must run frame by frame on a stream and its
  latency/FPS must be measured. That is a separate piece of work: YOLO at 15 fps
  for tracking, plus ViT and ego-motion at 5 fps.
- The tracking caveat in section 3.
- Class names come from the `classes` list that `inference.py` writes into the
  risk JSON. Older JSON files without it are read by the number of
  probabilities: 4 means the archived slight/moderate/high setup. Colours exist
  for 3 and 4 classes (`PALETTES` at the top of the script); add one for any
  other number.
- `--save` writes `mp4v` MP4. If a player cannot open it, re-encode with
  `ffmpeg -i demo.mp4 -c:v libx264 demo_h264.mp4`.
- The alarm uses the config threshold, not the tuned one (see section 2).
- So far tested only with a synthetic risk timeline. No `inference.py` output
  from a trained model has been played yet.
