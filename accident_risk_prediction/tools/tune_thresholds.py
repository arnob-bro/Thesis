"""Choose decision thresholds on VALIDATION, then apply them unchanged to test.

    python -m tools.tune_thresholds --config configs/config.yaml --only full graph_only no_scene

For every finished run (runs/<exp>/fold<k>_seed<s>/):

1. If the run has no predictions_val.csv / anticipation_val.json yet, they are
   written with evaluate.py --split val (same checkpoint, same config).
2. Class thresholds: the default decision is P(risk >= k) >= 0.5 for every k.
   Here one threshold per boundary (t_1 ... t_{C-1}) is picked on validation
   to maximise macro-F1. Prediction = number of boundaries k with
   P(risk >= k) >= t_k, counted while they keep holding (ordinal).
3. Alarm threshold: the highest threshold on the anticipation sweep whose
   VALIDATION event recall is >= --target-recall (default 0.8). The test
   anticipation numbers are then read at that same threshold.

Writes thresholds.json and metrics_test_tuned.json into each run folder and
runs/summary_tuned.md (mean +/- std over folds x seeds). Nothing about the
test split is used to choose anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from utils.config import load_config
from utils.metrics import compute_metrics
from utils.windows import risk_names

GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


def read_preds(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with path.open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    pcols = [c for c in rows[0] if c.startswith("p_")]
    y = np.asarray([int(r["risk_true"]) for r in rows])
    p = np.asarray([[float(r[c]) for c in pcols] for r in rows])
    p = p / p.sum(axis=1, keepdims=True)          # saved probabilities are rounded to 4 decimals
    return y, p, [c[2:] for c in pcols]


def decide(p: np.ndarray, t: Sequence[float]) -> np.ndarray:
    """Ordinal decision: climb while P(risk >= k) >= t_k."""
    ge = np.cumsum(p[:, ::-1], axis=1)[:, ::-1][:, 1:]      # [N, C-1]: P(risk >= k), k = 1..C-1
    ok = ge >= np.asarray(t)[None, :]
    return np.cumprod(ok, axis=1).sum(axis=1)


def macro_f1(y: np.ndarray, pred: np.ndarray, n_cls: int) -> float:
    f1 = []
    for c in range(n_cls):
        tp = np.sum((pred == c) & (y == c))
        denom = np.sum(pred == c) + np.sum(y == c)
        if np.sum(y == c):
            f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def fit_class_thresholds(y: np.ndarray, p: np.ndarray) -> Tuple[Tuple[float, ...], float]:
    n_cls = p.shape[1]
    best, best_t = -1.0, (0.5,) * (n_cls - 1)
    for t in product(GRID, repeat=n_cls - 1):
        s = macro_f1(y, decide(p, t), n_cls)
        if s > best + 1e-9:
            best, best_t = s, tuple(float(x) for x in t)
    return best_t, best


def alarm_point(sweep: List[Dict], thr: float) -> Dict:
    return min(sweep, key=lambda q: abs(q["threshold"] - thr))


def ensure_val(run: Path) -> bool:
    if (run / "predictions_val.csv").exists() and (run / "anticipation_val.json").exists():
        return True
    r = subprocess.run([sys.executable, "evaluate.py", "--run", str(run), "--split", "val"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  {run}: evaluate --split val failed\n{r.stderr[-800:]}")
        return False
    return True


def tune_run(run: Path, target_recall: float) -> Dict:
    cfg = load_config(run / "config_used.yaml")
    names = risk_names(cfg.event_labeling)
    yv, pv, _ = read_preds(run / "predictions_val.csv")
    yt, pt, _ = read_preds(run / "predictions_test.csv")
    t, val_f1 = fit_class_thresholds(yv, pv)
    m = compute_metrics(yt, decide(pt, t), pt, num_classes=pt.shape[1], class_names=names)

    out = {"f1": m["f1"], "accuracy": m["accuracy"], "risky_recall": m["risky_recall"],
           "ordinal_mae": m["ordinal_mae"], "roc_auc": m["roc_auc"],
           "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"]}
    sv = json.loads((run / "anticipation_val.json").read_text(encoding="utf-8"))["sweep"]
    at = json.loads((run / "anticipation_test.json").read_text(encoding="utf-8"))
    ok = [q for q in sv if q["event_recall"] >= target_recall]
    alarm_thr = max(ok, key=lambda q: q["threshold"])["threshold"] if ok else min(q["threshold"] for q in sv)
    pt_test = alarm_point(at["sweep"], alarm_thr)
    out.update(average_precision=at["average_precision"], alarm_threshold=alarm_thr,
               event_recall=pt_test["event_recall"], mean_tta_s=pt_test["mean_tta_s"],
               false_alarms_per_min=pt_test["false_alarms_per_min"])
    (run / "thresholds.json").write_text(json.dumps(
        {"class_thresholds": t, "val_macro_f1": val_f1, "alarm_threshold": alarm_thr,
         "target_recall": target_recall, "classes": names}, indent=2), encoding="utf-8")
    (run / "metrics_test_tuned.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Tune decision thresholds on validation")
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="*", default=None, help="Experiment folders under runs/ (default: all)")
    p.add_argument("--target-recall", type=float, default=0.8)
    args = p.parse_args()
    root = Path(load_config(args.config).paths.runs)

    exps = args.only or sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("fold*_seed*")))
    cols = ["f1", "accuracy", "risky_recall", "ordinal_mae", "roc_auc", "average_precision",
            "event_recall", "mean_tta_s", "false_alarms_per_min"]
    lines = ["Thresholds chosen on validation, applied to test "
             f"(alarm: highest threshold with validation event recall >= {args.target_recall}).", "",
             "| experiment | runs | " + " | ".join(cols) + " | per-class F1 |", "|---|---|" + "---|" * (len(cols) + 1)]
    for exp in exps:
        res = []
        for run in sorted((root / exp).glob("fold*_seed*")):
            if not (run / "predictions_test.csv").exists() or not ensure_val(run):
                continue
            res.append(tune_run(run, args.target_recall))
        if not res:
            continue
        cells = [f"{np.mean([r[c] for r in res]):.3f} ± {np.std([r[c] for r in res]):.3f}" for c in cols]
        names = list(res[0]["per_class"])
        pcf = " / ".join(f"{np.mean([r['per_class'][n]['f1'] for r in res]):.2f}" for n in names)
        lines.append(f"| {exp} | {len(res)} | " + " | ".join(cells) + f" | {pcf} ({'/'.join(names)}) |")
        print(f"{exp}: {len(res)} runs tuned")
    (root / "summary_tuned.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
