"""Make the comparison figures for one experiment (all runs under outputs/<experiment>/).

Usage:
    python -m src.plot --experiment arch                 # every run in outputs/arch/
    python -m src.plot --experiment arch --runs small med large   # pick + order runs

Writes to outputs/<experiment>/plots/:
    metrics_bars.png    one panel per metric; for every model a TRAIN bar and a TEST bar
    samples_grid.png    one row per model, 5 generated images each (same noise seeds)
    loss_curves.png     training loss and held-out (test) loss vs. step
    metrics_table.csv / metrics_table.md   the numbers behind the bar chart

A run is included only if training finished and wrote metrics.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colour-blind-safe pair (validated categorical slots 1 and 2): blue = train, orange = test.
TRAIN_C, TEST_C = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("fm_loss", "Flow matching loss"), ("fid", "FID (lower is better)"), ("kid", "KID (lower is better)")]
# Natural ordering of variants inside each axis, so bars read small -> large etc.
ORDER = ["small", "med", "large", "linear", "cosine", "vp", "independent", "uniform", "ot"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--runs_dir", default=os.environ.get("CFM_OUTPUT_DIR", "outputs"),
                   help="Root output folder (default: $CFM_OUTPUT_DIR, set by jobs/env.sh to your scratch space)")
    p.add_argument("--runs", nargs="*", default=None, help="Run names to include, in this order")
    return p.parse_args()


def sort_key(name: str):
    if name in ORDER:
        return (0, ORDER.index(name), 0.0, name)
    try:  # EMA runs are named after their decay, e.g. "0.999"; also handle "ema0.999"
        return (1, 0, float(name.replace("ema", "")), name)
    except ValueError:
        return (2, 0, 0.0, name)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_runs(exp_dir: Path, names):
    runs = []
    candidates = names if names else sorted((d.name for d in exp_dir.iterdir() if d.is_dir() and d.name != "plots"),
                                            key=sort_key)
    for n in candidates:
        m = exp_dir / n / "metrics.json"
        if not m.exists():
            print(f"[plot] skipping {n}: no metrics.json yet (still training or failed?)")
            continue
        runs.append((n, json.loads(m.read_text()), exp_dir / n))
    return runs


def bar_chart(runs, out: Path, experiment: str):
    metrics = [(k, t) for k, t in METRICS if any(k in r[1]["train"] for r in runs)]
    names = [r[0] for r in runs]
    x = np.arange(len(names))
    w = 0.38
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(4.0, 1.3 * len(names) + 2) * len(metrics) / 1.6, 3.6),
                             squeeze=False)
    for ax, (key, title) in zip(axes[0], metrics):
        tr = [r[1]["train"].get(key, np.nan) for r in runs]
        te = [r[1]["test"].get(key, np.nan) for r in runs]
        ax.bar(x - w / 2 - 0.01, tr, w, color=TRAIN_C, label="train set", edgecolor="white", linewidth=1)
        ax.bar(x + w / 2 + 0.01, te, w, color=TEST_C, label="test set", edgecolor="white", linewidth=1)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xticks(x, names, rotation=0 if len(names) < 5 else 30)
        style(ax)
    axes[0][0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle(f"Experiment: {experiment}", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def samples_grid(runs, out: Path):
    rows = [(n, np.load(d / "samples_5.npy")) for n, _, d in runs if (d / "samples_5.npy").exists()]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 5, figsize=(5 * 1.4 + 1.2, len(rows) * 1.45 + 0.3), squeeze=False)
    for i, (name, imgs) in enumerate(rows):
        for j in range(5):
            ax = axes[i][j]
            if j < len(imgs):
                ax.imshow(imgs[j], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[i][0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def loss_curves(runs, out: Path):
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for i, (name, _, d) in enumerate(runs):
        log = d / "log.csv"
        if not log.exists():
            continue
        rows = list(csv.DictReader(open(log)))
        c = palette[i % len(palette)]
        s = [int(r["step"]) for r in rows]
        axes[0].plot(s, [float(r["train_loss"]) for r in rows], color=c, lw=1.5, label=name)
        vt = [(int(r["step"]), float(r["test_loss"])) for r in rows if r["test_loss"]]
        if vt:
            axes[1].plot(*zip(*vt), color=c, lw=1.5, marker="o", ms=3, label=name)
    for ax, t in zip(axes, ["Training loss", "Test-set loss"]):
        ax.set_title(t, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("step", color=TEXT2)
        style(ax)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def table(runs, out_dir: Path):
    cols = ["run", "params_M", "steps"] + [f"{s}_{k}" for k, _ in METRICS for s in ("train", "test")]
    lines = []
    for n, m, _ in runs:
        row = {"run": n, "params_M": round((m.get("params") or 0) / 1e6, 2), "steps": m.get("steps")}
        for k, _ in METRICS:
            for s in ("train", "test"):
                v = m[s].get(k)
                row[f"{s}_{k}"] = "" if v is None else round(v, 5)
        lines.append(row)
    with open(out_dir / "metrics_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(lines)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in lines]
    (out_dir / "metrics_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    a = parse_args()
    exp_dir = Path(a.runs_dir) / a.experiment
    runs = load_runs(exp_dir, a.runs)
    if not runs:
        raise SystemExit(f"No finished runs (with metrics.json) in {exp_dir}")
    out = exp_dir / "plots"
    out.mkdir(exist_ok=True)
    bar_chart(runs, out / "metrics_bars.png", a.experiment)
    samples_grid(runs, out / "samples_grid.png")
    loss_curves(runs, out / "loss_curves.png")
    table(runs, out)
    print(f"[plot] wrote figures to {out}/")


if __name__ == "__main__":
    main()
