"""Paired significance tests: full model vs ablations and vs baselines.

    python -m tools.significance --config configs/config.yaml
    python -m tools.significance --config configs/config.yaml --reference full --seeds 42 1 2

Pairs are (fold, seed) cells: the reference run and the other run on the same
test fold with the same seed. Deterministic baselines (majority, tau rules)
have one result per fold, which is paired with every seed of that fold.

Test: two-sided Wilcoxon signed-rank on the paired differences, Holm-corrected
within each metric. Also reports the mean difference, a 95% bootstrap CI of
the mean difference (resampling cells), and in how many cells the reference
won. Note: cells from the same fold share test videos, so they are not fully
independent; the CI and the per-fold win count are the safer summaries.

Output: runs/significance.md and runs/significance.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

from utils.config import load_config

# metric -> (higher is better?, label)
METRICS = {
    "f1": (True, "macro-F1"),
    "roc_auc": (True, "AUC"),
    "risky_recall": (True, "risky recall"),
    "ordinal_mae": (False, "ordinal MAE"),
    "average_precision": (True, "anticipation AP"),
    "false_alarms_per_min": (False, "false alarms/min"),
}
Cell = Tuple[int, int]   # (fold, seed)


def model_runs(root: Path, name: str, seeds: List[int], tuned: bool = False) -> Dict[Cell, Dict[str, float]]:
    out: Dict[Cell, Dict[str, float]] = {}
    for d in sorted((root / name).glob("fold*_seed*")):
        f = d / "metrics_test.json"
        if not f.exists():
            continue
        fold, seed = d.name[4:].split("_seed")
        if int(seed) not in seeds:
            continue
        if tuned:   # thresholds chosen on validation (tools/tune_thresholds.py)
            t = d / "metrics_test_tuned.json"
            if not t.exists():
                continue
            m = json.loads(t.read_text(encoding="utf-8"))
            out[(int(fold), int(seed))] = {k: float(m[k]) for k in
                                           ("f1", "roc_auc", "risky_recall", "ordinal_mae",
                                            "average_precision", "false_alarms_per_min")}
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        row = {k: float(m[k]) for k in ("f1", "roc_auc", "risky_recall", "ordinal_mae")}
        a = d / "anticipation_test.json"
        if a.exists():
            an = json.loads(a.read_text(encoding="utf-8"))
            row["average_precision"] = float(an["average_precision"])
            row["false_alarms_per_min"] = float(an["at_threshold"]["false_alarms_per_min"])
        out[(int(fold), int(seed))] = row
    return out


def baseline_runs(root: Path, seeds: List[int], default_seed: int,
                  folder_name: str = "baselines") -> Dict[str, Dict[Cell, Dict[str, float]]]:
    """{baseline: {(fold, seed): metrics}}; seed -1 = deterministic (pairs with any seed)."""
    out: Dict[str, Dict[Cell, Dict[str, float]]] = {}
    for seed in seeds:
        folder = root / folder_name / ("" if seed == default_seed else f"seed{seed}")
        res, ant = folder / "results.csv", folder / "anticipation.csv"
        if not res.exists():
            continue
        with res.open(encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                det = r["baseline"] in ("majority", "tau_fixed", "tau_tuned")
                cell = (int(r["fold"]), -1 if det else seed)
                out.setdefault(r["baseline"], {})[cell] = {k: float(r[k]) for k in
                                                           ("f1", "roc_auc", "risky_recall", "ordinal_mae")}
        if ant.exists():
            with ant.open(encoding="utf-8") as fp:
                for r in csv.DictReader(fp):
                    cell = (int(r["fold"]), -1)
                    out.setdefault(r["baseline"], {}).setdefault(cell, {}).update(
                        average_precision=float(r["average_precision"]),
                        false_alarms_per_min=float(r["false_alarms_per_min"]))
    return out


def pair(ref: Dict[Cell, Dict], other: Dict[Cell, Dict], metric: str) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    a, b, folds = [], [], []
    for (fold, seed), m in sorted(ref.items()):
        o = other.get((fold, seed)) or other.get((fold, -1))
        if o is None or metric not in m or metric not in o:
            continue
        a.append(m[metric]); b.append(o[metric]); folds.append(fold)
    return np.asarray(a), np.asarray(b), folds


def bootstrap_ci(d: np.ndarray, n: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(ps: List[float]) -> List[float]:
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main() -> None:
    p = argparse.ArgumentParser(description="Paired significance tests over folds x seeds")
    p.add_argument("--config", required=True)
    p.add_argument("--reference", default="full")
    p.add_argument("--seeds", nargs="*", type=int, default=[42, 1, 2])
    p.add_argument("--against", nargs="*", default=None,
                   help="Experiments / baselines to compare (default: all found)")
    p.add_argument("--tuned", action="store_true",
                   help="Use the model runs' validation-tuned metrics (metrics_test_tuned.json)")
    args = p.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg.paths.runs)

    ref = model_runs(root, args.reference, args.seeds, args.tuned)
    if not ref:
        raise SystemExit(f"No finished runs in {root / args.reference}")
    others: Dict[str, Dict[Cell, Dict]] = {}
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name not in (args.reference, "baselines", "baselines_tuned", "logs", "detector") and any(d.glob("fold*_seed*")):
            runs = model_runs(root, d.name, args.seeds, args.tuned)
            if runs:
                others[d.name] = runs
    for name, runs in baseline_runs(root, args.seeds, int(cfg.seed),
                                    "baselines_tuned" if args.tuned else "baselines").items():
        if name != "majority":
            others[f"baseline:{name}"] = runs
    if args.against:
        others = {k: v for k, v in others.items() if k in args.against or k.split(":")[-1] in args.against}

    rows: List[Dict[str, object]] = []
    for metric, (higher, label) in METRICS.items():
        block = []
        for name, runs in others.items():
            a, b, folds = pair(ref, runs, metric)
            if len(a) < 3:
                continue
            d = a - b if higher else b - a          # > 0 means the reference is better
            try:
                pval = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                pval = float("nan")
            lo, hi = bootstrap_ci(d)
            fold_wins = sum(np.mean(d[np.asarray(folds) == f]) > 0 for f in sorted(set(folds)))
            block.append({"metric": label, "other": name, "n": len(d),
                          "reference": float(a.mean()), "other_value": float(b.mean()),
                          "ref_better_by": float(d.mean()), "ci_low": lo, "ci_high": hi,
                          "cells_won": f"{int((d > 0).sum())}/{len(d)}",
                          "folds_won": f"{fold_wins}/{len(set(folds))}", "p": pval})
        for r, adj in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = adj
        rows.extend(block)

    tag = "_tuned" if args.tuned else ""
    out_csv, out_md = root / f"significance{tag}.csv", root / f"significance{tag}.md"
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = [f"Reference: **{args.reference}**, seeds {args.seeds}"
             + (", model decision/alarm thresholds chosen on validation" if args.tuned else "") + ". "
             "'better by' > 0 means the reference is better (sign flipped for MAE and false alarms).", ""]
    for metric_label in dict.fromkeys(r["metric"] for r in rows):
        lines += [f"### {metric_label}", "",
                  "| vs | n | reference | other | ref better by [95% CI] | cells won | folds won | p (Holm) |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["metric"] == metric_label):
            star = " *" if r["p_holm"] < 0.05 else ""
            lines.append(f"| {r['other']} | {r['n']} | {r['reference']:.3f} | {r['other_value']:.3f} | "
                         f"{r['ref_better_by']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
                         f"{r['cells_won']} | {r['folds_won']} | {r['p_holm']:.4f}{star} |")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {out_md} and {out_csv}")


if __name__ == "__main__":
    main()
