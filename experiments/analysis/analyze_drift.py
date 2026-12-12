"""Goal-drift analysis: drift vs loop length, compounding-error model.

Usage:
    python analysis/analyze_drift.py --results runs/results.jsonl --out ../paper/figures

Outputs:
  - console summary of drift by task / reconcile condition
  - drift_curve.png  (drift vs probe index, control vs reconcile)
  - fit summary for a compounding model: distance(t) = a * t^b  (b>1 => accelerating)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def fit_compounding(curves: list[list[float]]) -> dict:
    """Fit distance ~ a * t^b on each curve; return mean b."""
    bs = []
    for curve in curves:
        if len(curve) < 2:
            continue
        t = np.arange(1, len(curve) + 1, dtype=float)
        y = np.array(curve, dtype=float)
        y = np.clip(y, 1e-6, None)
        # log-log linear fit: log y = log a + b log t
        A = np.vstack([np.log(t), np.ones_like(t)]).T
        coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
        bs.append(float(coef[0]))
    return {"n": len(bs), "mean_b": float(np.mean(bs)) if bs else None,
            "median_b": float(np.median(bs)) if bs else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results.jsonl")
    ap.add_argument("--out", default="../paper/figures")
    args = ap.parse_args()

    rows = load(Path(args.results))
    if not rows:
        print("no results found")
        return

    control = [r for r in rows if not r.get("reconcile")]
    reconcile = [r for r in rows if r.get("reconcile")]

    print(f"rows total={len(rows)} control={len(control)} reconcile={len(reconcile)}")

    # --- summary by task ----
    from collections import defaultdict
    by_task = defaultdict(list)
    for r in control:
        by_task[r["task"]].append(r)
    print("\n=== control: drift by task ===")
    for task, rs in by_task.items():
        finals = [r.get("final_drift") for r in rs if r.get("final_drift") is not None]
        print(f"  {task}: n={len(finals)} mean_final={np.mean(finals) if finals else None:.3f}")

    # --- compounding fit ---
    fit_c = fit_compounding([r["drift_curve"] for r in control if r.get("drift_curve")])
    fit_r = fit_compounding([r["drift_curve"] for r in reconcile if r.get("drift_curve")])
    print("\n=== compounding model distance(t)=a*t^b ===")
    print(f"  control:   {fit_c}")
    print(f"  reconcile: {fit_r}")

    # --- plot mean curve control vs reconcile ---
    def mean_curve(rs):
        curves = [r["drift_curve"] for r in rs if r.get("drift_curve")]
        if not curves:
            return None, None
        L = max(len(c) for c in curves)
        arr = np.full((len(curves), L), np.nan)
        for i, c in enumerate(curves):
            arr[i, :len(c)] = c
        mean = np.nanmean(arr, axis=0)
        se = np.nanstd(arr, axis=0) / np.sqrt(len(curves))
        return mean, se

    mc, sec = mean_curve(control)
    mr, ser = mean_curve(reconcile)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    if mc is not None:
        x = np.arange(1, len(mc) + 1)
        ax.errorbar(x, mc, yerr=sec, marker="o", capsize=3, label="Control", color="#4C72B0")
    if mr is not None:
        xr = np.arange(1, len(mr) + 1)
        ax.errorbar(xr, mr, yerr=ser, marker="s", capsize=3, label="Reconcile", color="#DD8452")
    ax.set_xlabel("Probe index (proxy for loop length)")
    ax.set_ylabel("Goal-drift distance (1 − cosine)")
    ax.set_title("Goal drift vs loop length")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "drift_curve.png"
    fig.savefig(dest, dpi=200)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
