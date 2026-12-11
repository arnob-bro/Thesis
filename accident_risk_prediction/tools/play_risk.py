"""Play a video with the model's risk prediction drawn on it, in sync.

First run inference to get the risk timeline, then play it back:

    python inference.py --run runs/full/fold0_seed0 --video data/raw_videos/test/12.mp4
    python -m tools.play_risk --video data/raw_videos/test/12.mp4 --risk outputs/<id>_risk.json

At every moment only the latest prediction whose window ENDS at or before the
current time is shown, so the overlay shows exactly what the model knew then
(nothing from the future). The first `sequence.length` frames (~2.4 s) have no
prediction yet ("warming up").

Options
    --events data/annotations/collision_events.json   also show marked events
                                                       (ground truth) on the timeline
    --save out.mp4                                     write an annotated video
                                                       instead of opening a window

Player keys
    space        play / pause
    d / a        +1 / -1 frame
    l / j        +1 s / -1 s
    L / J        +10 s / -10 s
    + / -        playback speed up / down
    click        on the timeline strip: jump there
    q / Esc      quit
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

# BGR colours, least to most urgent. Set from the timeline file in load_timeline().
PALETTES = {
    3: [(80, 175, 76), (0, 140, 255), (40, 40, 230)],                    # green, orange, red
    4: [(80, 175, 76), (59, 200, 245), (0, 140, 255), (40, 40, 230)],    # green, yellow, orange, red
}
LEGACY_NAMES = {3: ["SAFE", "CAUTION", "DANGER"], 4: ["SAFE", "SLIGHT", "MODERATE", "HIGH"]}
NAMES = LEGACY_NAMES[3]
COLORS = PALETTES[3]
EVENT_COLORS = {"collision": (40, 40, 230), "near_miss": (0, 200, 255), "loss_of_control": (200, 80, 200)}
STRIP_H = 80
MAX_W = 1280


def load_timeline(path: Path) -> Dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    tl = sorted(data["timeline"], key=lambda t: t["time_s"])
    global NAMES, COLORS
    n = len(data.get("classes") or (tl[0]["probabilities"] if tl else [])) or 3
    NAMES = [c.upper() for c in data["classes"]] if data.get("classes") else LEGACY_NAMES.get(n, LEGACY_NAMES[3])
    COLORS = PALETTES.get(n) or [PALETTES[4][min(i, 3)] for i in range(n)]
    if not tl:
        raise SystemExit(f"{path} has an empty timeline")
    return {"video": data.get("video"), "timeline": tl, "times": [t["time_s"] for t in tl]}


def load_gt(events_file: Optional[str], video_name: str) -> List[Dict]:
    if not events_file:
        return []
    from utils.events import load_events
    entry = load_events(events_file)["videos"].get(video_name)
    if entry is None:
        print(f"[play_risk] {video_name} not found in {events_file}; no ground truth shown")
        return []
    return entry.get("events", [])


def prediction_at(risk: Dict, t: float) -> Optional[Dict]:
    """Latest prediction made at or before time t (causal)."""
    i = bisect.bisect_right(risk["times"], t + 1e-6) - 1
    return risk["timeline"][i] if i >= 0 else None


def fmt_time(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def build_strip(risk: Dict, gt: List[Dict], duration: float, width: int) -> np.ndarray:
    """Whole-video risk timeline: coloured risk level band + alarm score curve + ground-truth ticks."""
    strip = np.full((STRIP_H, width, 3), 30, np.uint8)
    band_top, band_bot = 6, STRIP_H - 18
    x_of = lambda t: int(np.clip(t / duration, 0, 1) * (width - 1))
    tl = risk["timeline"]
    for k, cur in enumerate(tl):
        x0 = x_of(cur["time_s"])
        x1 = x_of(tl[k + 1]["time_s"]) if k + 1 < len(tl) else x_of(duration)
        lvl = int(cur["risk_level"])
        h = int((band_bot - band_top) * (lvl + 1) / len(NAMES))
        cv2.rectangle(strip, (x0, band_bot - h), (max(x0, x1 - 1), band_bot), COLORS[lvl], -1)
    pts = np.array([[x_of(t["time_s"]), int(band_bot - (band_bot - band_top) * t["alarm_score"])] for t in tl],
                   np.int32)
    cv2.polylines(strip, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
    for ev in gt:
        x = x_of(ev["time_s"])
        c = EVENT_COLORS.get(ev["type"], (255, 255, 255))
        cv2.line(strip, (x, 0), (x, band_bot), c, 2)
        cv2.drawMarker(strip, (x, band_bot + 9), c, cv2.MARKER_TRIANGLE_UP, 10, 2)
    text(strip, "risk level (bars), alarm score (line)" + (", marked events (ticks)" if gt else ""),
         (6, STRIP_H - 4), 0.4, (200, 200, 200))
    return strip


def draw_overlay(frame: np.ndarray, pred: Optional[Dict], t: float, duration: float,
                 gt: List[Dict], speed: float, paused: bool) -> None:
    h, w = frame.shape[:2]
    panel_w, panel_h = 270, 150
    roi = frame[8:8 + panel_h, 8:8 + panel_w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    x, y = 18, 34
    if pred is None:
        text(frame, "warming up...", (x, y), 0.75, (200, 200, 200), 2)
    else:
        lvl = int(pred["risk_level"])
        text(frame, f"RISK: {NAMES[lvl]}", (x, y), 0.8, COLORS[lvl], 2)
        ttc = pred.get("ttc_pred_s")
        text(frame, f"pred. time to event: {ttc:.1f} s" if ttc is not None else "pred. time to event: -",
             (x, y + 24), 0.5)
        for i, p in enumerate(pred["probabilities"][:len(NAMES)]):
            yy = y + 40 + i * 18
            cv2.rectangle(frame, (x + 80, yy), (x + 80 + int(160 * p), yy + 12), COLORS[i], -1)
            text(frame, f"{NAMES[i].lower():<8}", (x, yy + 11), 0.42)
            text(frame, f"{p:.2f}", (x + 200, yy + 11), 0.42)
        if pred["alarm"] and int(t * 4) % 2 == 0:   # flash at 2 Hz (video time, so saved videos flash too)
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)
            text(frame, "ALARM", (w // 2 - 70, 50), 1.4, (0, 0, 255), 3)
    # nearest marked event (ground truth), so the lead time is visible while watching
    nxt = [e for e in gt if e["time_s"] >= t]
    if nxt:
        e = nxt[0]
        text(frame, f"GT {e['type']} in {e['time_s'] - t:.1f} s", (w - 250, h - 14), 0.55,
             EVENT_COLORS.get(e["type"], (255, 255, 255)))
    status = f"{fmt_time(t)} / {fmt_time(duration)}  x{speed:g}" + ("  PAUSED" if paused else "")
    text(frame, status, (10, h - 14), 0.55)


def compose(frame, risk, gt, strip, t, duration, speed, paused, scale):
    if scale != 1.0:
        frame = cv2.resize(frame, (strip.shape[1], int(frame.shape[0] * scale)))
    else:
        frame = frame.copy()
    draw_overlay(frame, prediction_at(risk, t), t, duration, gt, speed, paused)
    s = strip.copy()
    cx = int(np.clip(t / duration, 0, 1) * (s.shape[1] - 1))
    cv2.line(s, (cx, 0), (cx, STRIP_H), (255, 255, 255), 2)
    return np.vstack([frame, s])


def main() -> None:
    p = argparse.ArgumentParser(description="Play a video with its risk prediction overlaid")
    p.add_argument("--video", required=True)
    p.add_argument("--risk", required=True, help="<id>_risk.json written by inference.py")
    p.add_argument("--events", help="collision_events.json, to also show the marked (ground-truth) events")
    p.add_argument("--save", help="Write an annotated video here instead of opening a window")
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()

    video = Path(args.video)
    risk = load_timeline(Path(args.risk))
    if risk["video"] and risk["video"] != video.name:
        print(f"[play_risk] warning: risk file was made for {risk['video']}, playing {video.name}")
    gt = load_gt(args.events, video.name)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = max(n / fps, risk["times"][-1]) if n > 0 else risk["times"][-1] + 1
    scale = min(1.0, MAX_W / w)
    out_w = int(w * scale)
    strip = build_strip(risk, gt, duration, out_w)

    if args.save:
        out_h = int(h * scale) + STRIP_H
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        if not writer.isOpened():   # OpenCV otherwise fails silently and writes nothing
            raise SystemExit(f"Cannot write {args.save} (check the folder and the .mp4 extension)")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(compose(frame, risk, gt, strip, i / fps, duration, 1.0, False, scale))
            i += 1
            if i % int(fps * 10) == 0:
                print(f"  {fmt_time(i / fps)} / {fmt_time(duration)}", end="\r")
        writer.release()
        cap.release()
        print(f"\nWrote {args.save} ({i} frames)")
        return

    win = "risk playback"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"seek": None}
    frame_h = int(h * scale)

    def on_mouse(event, mx, my, *_):
        if event == cv2.EVENT_LBUTTONDOWN and my >= frame_h:
            state["seek"] = int(mx / max(out_w - 1, 1) * duration * fps)

    cv2.setMouseCallback(win, on_mouse)
    speed, paused = args.speed, False
    idx = 0
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Video has no frames")
    t_wall, t_vid0 = time.perf_counter(), 0.0

    def seek(target: int):
        nonlocal idx, frame, t_wall, t_vid0
        target = int(np.clip(target, 0, max(n - 1, 0)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok_, f = cap.read()
        if ok_:
            idx, frame = target, f
        t_wall, t_vid0 = time.perf_counter(), idx / fps

    while True:
        cv2.imshow(win, compose(frame, risk, gt, strip, idx / fps, duration, speed, paused, scale))
        key = cv2.waitKeyEx(1 if not paused else 30)
        ch = key & 0xFF if key != -1 else -1
        if ch in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        jump = {ord("d"): 1, ord("a"): -1, ord("l"): int(fps), ord("j"): -int(fps),
                ord("L"): int(10 * fps), ord("J"): -int(10 * fps)}.get(ch)
        if ch == ord(" "):
            paused = not paused
            t_wall, t_vid0 = time.perf_counter(), idx / fps
        elif ch in (ord("+"), ord("=")):
            speed = min(speed * 2, 8.0); t_wall, t_vid0 = time.perf_counter(), idx / fps
        elif ch == ord("-"):
            speed = max(speed / 2, 0.125); t_wall, t_vid0 = time.perf_counter(), idx / fps
        elif jump is not None:
            seek(idx + jump)
        if state["seek"] is not None:
            seek(state["seek"]); state["seek"] = None
        if paused:
            continue
        # keep to wall-clock time: skip frames if drawing is slower than the video
        target = int((t_vid0 + (time.perf_counter() - t_wall) * speed) * fps)
        if target <= idx:
            continue
        ok = True
        while idx < target:
            if idx + 1 < target:
                ok = cap.grab()          # skipped frame: no decode
            else:
                ok, f = cap.read()
                if ok:
                    frame = f
            if not ok:
                paused = True            # end of video
                break
            idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
