"""Make the comparison figures for one smoke/sweep job (every model folder inside it).

Usage:
    python -m src.plot --job_id 1234                                   # finds output/*/*_1234/
    python -m src.plot --group_dir output/sweep/sweep_arch_1234 --runs small med large   # pick + order

Writes to <job folder>/plots/:
    metrics_bars.png    one panel per metric; for every model a TRAIN bar and a TEST bar
    samples_grid.png    one row per model, 5 generated images each (same noise seeds)
    loss_curves.png     training loss and held-out (test) loss vs. step
    metrics_table.csv / metrics_table.md   the numbers behind the bar chart

A model is included only if training finished and wrote metrics.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colour-blind-safe pair (validated categorical slots 1 and 2): blue = train, orange = test.
TRAIN_C, TEST_C = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("fm_loss", "Flow matching loss"), ("fid", "FID (lower is better)"), ("kid", "KID (lower is better)")]
# Natural ordering of variants inside each axis. Architecture sizes are ordered as they
# appear in the arch config YAML (filled in by main()), then paths, then couplings.
ORDER = ["linear", "cosine", "vp", "independent", "uniform", "ot"]


def parse_args():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--group_dir", help="The job folder, e.g. output/sweep/sweep_arch_1234")
    g.add_argument("--job_id", help="Find the job folder from its SLURM job id")
    p.add_argument("--output_root", default=None, help="Parent of output/ (only used with --job_id)")
    p.add_argument("--runs", nargs="*", default=None, help="Model folders to include, in this order")
    p.add_argument("--plots_name", default="plots", help="Sub-folder of the job folder to write figures to")
    p.add_argument("--axis", choices=list(AXES), default=None,
                   help="Axis being compared (default: guessed from the experiment name or from the runs)")
    p.add_argument("--arch_config", default=None,
                   help="Arch size YAML, only used to order size names (default: configs/arch_sizes.yaml)")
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
    candidates = names if names else sorted((d.name for d in exp_dir.iterdir() if d.is_dir() and not d.name.startswith("plots")),
                                            key=sort_key)
    for n in candidates:
        m = exp_dir / n / "metrics.json"
        if not m.exists():
            print(f"[plot] skipping {n}: no metrics.json yet (still training or failed?)")
            continue
        runs.append((n, json.loads(m.read_text()), exp_dir / n))
    return runs


# ---- labels and titles, built from each run's saved settings (metrics.json) ----
# experiment axis -> (field in metrics.json, human title)
AXES = {"arch": ("arch", "Architecture size"), "path": ("path", "Probability path"),
        "coupling": ("coupling", "Data pairing"), "ema": ("ema_decay", "EMA decay")}


def fmt_value(field: str, m: dict) -> str:
    v = m.get(field)
    if field == "arch":
        return f"{v} ({(m.get('params') or 0) / 1e6:.2f}M)"
    if field == "ema_decay":
        return "0 (off)" if not v else f"{v:g}"
    return str(v)


def pick_axis(runs, experiment: str, axis: str | None):
    """Which axis this plot compares: --axis, else the experiment name (arch, smoke_arch, ...),
    else the one setting that differs between runs. None if it can't tell."""
    if axis:
        return axis
    from .outdirs import axis_from_group
    if axis_from_group(experiment):
        return axis_from_group(experiment)
    differing = [a for a, (f, _) in AXES.items() if len({str(r[1].get(f)) for r in runs}) > 1]
    return differing[0] if len(differing) == 1 else None


def describe(runs, experiment: str, axis: str | None):
    """Returns (labels per run, title line, settings line)."""
    if axis:
        field, axis_title = AXES[axis]
        labels = [fmt_value(field, m) for _, m, _ in runs]
        if len(set(labels)) < len(labels):  # same setting twice: fall back to run folder names
            labels = [f"{n}: {l}" for (n, _, _), l in zip(runs, labels)]
    else:
        field, axis_title = None, "Runs"
        labels = [n for n, _, _ in runs]
    title = f"{experiment}  |  {axis_title}: {', '.join(labels)}"
    parts = []
    for a, (f, t) in AXES.items():
        if f == field:
            continue
        vals = {fmt_value(f, m) for _, m, _ in runs}
        parts.append(f"{t}: {vals.pop() if len(vals) == 1 else 'varies'}")
    data = {f"{m.get('image_size')}px {m.get('resize_filter') or ''}".strip() for _, m, _ in runs}
    parts.append(f"data: {data.pop() if len(data) == 1 else 'varies'}")
    steps = {m.get("steps") for _, m, _ in runs}
    parts.append(f"steps: {steps.pop() if len(steps) == 1 else 'varies'}")
    n_gen = {m.get("n_gen") for _, m, _ in runs}
    parts.append(f"FID/KID samples: {n_gen.pop() if len(n_gen) == 1 else 'varies'}")
    return labels, title, "Fixed: " + "  ·  ".join(parts)


def add_titles(fig, what: str, title: str, settings: str):
    fig.suptitle(f"{what}  —  {title}\n{settings}", color=TEXT, fontsize=10.5, x=0.01, ha="left",
                 linespacing=1.6)


def bar_chart(runs, labels, title, settings, out: Path):
    metrics = [(k, t) for k, t in METRICS if any(k in r[1]["train"] for r in runs)]
    x = np.arange(len(labels))
    w = 0.38
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(11.0, (1.3 * len(labels) + 2) * len(metrics) / 1.6), 4.2),
                             squeeze=False)
    for ax, (key, mtitle) in zip(axes[0], metrics):
        tr = [r[1]["train"].get(key, np.nan) for r in runs]
        te = [r[1]["test"].get(key, np.nan) for r in runs]
        ax.bar(x - w / 2 - 0.01, tr, w, color=TRAIN_C, label="train set", edgecolor="white", linewidth=1)
        ax.bar(x + w / 2 + 0.01, te, w, color=TEST_C, label="test set", edgecolor="white", linewidth=1)
        ax.set_title(mtitle, color=TEXT, fontsize=11, loc="left")
        ax.set_xticks(x, labels, rotation=0 if len(labels) < 4 else 30, ha="center" if len(labels) < 4 else "right")
        style(ax)
    axes[0][0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    add_titles(fig, "Final metrics", title, settings)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def samples_grid(runs, labels, title, settings, out: Path):
    rows = [(l, np.load(d / "samples_5.npy")) for (_, _, d), l in zip(runs, labels) if (d / "samples_5.npy").exists()]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 5, figsize=(max(10.0, 5 * 1.4 + 2.4), len(rows) * 1.45 + 1.0),
                             squeeze=False)
    for i, (label, imgs) in enumerate(rows):
        for j in range(5):
            ax = axes[i][j]
            if j < len(imgs):
                ax.imshow(imgs[j], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[i][0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, color=TEXT)
    add_titles(fig, "5 generated samples per model (same noise seeds)", title, settings)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def loss_curves(runs, labels, title, settings, out: Path):
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for i, ((_, _, d), label) in enumerate(zip(runs, labels)):
        log = d / "log.csv"
        if not log.exists():
            continue
        rows = list(csv.DictReader(open(log)))
        c = palette[i % len(palette)]
        s = [int(r["step"]) for r in rows]
        axes[0].plot(s, [float(r["train_loss"]) for r in rows], color=c, lw=1.5, label=label)
        vt = [(int(r["step"]), float(r["test_loss"])) for r in rows if r["test_loss"]]
        if vt:
            axes[1].plot(*zip(*vt), color=c, lw=1.5, marker="o", ms=3, label=label)
    for ax, t in zip(axes, ["Training loss", "Test-set loss"]):
        ax.set_title(t, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("step", color=TEXT2)
        style(ax)
    axes[1].legend(frameon=False, fontsize=9)
    add_titles(fig, "Flow matching loss during training", title, settings)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def table(runs, labels, title, settings, out_dir: Path):
    cols = ["run", "label", "arch", "path", "coupling", "ema_decay", "params_M", "steps"] + [f"{s}_{k}" for k, _ in METRICS for s in ("train", "test")]
    lines = []
    for (n, m, _), label in zip(runs, labels):
        row = {"run": n, "label": label, "arch": m.get("arch"), "path": m.get("path"),
               "coupling": m.get("coupling"), "ema_decay": m.get("ema_decay"), "params_M": round((m.get("params") or 0) / 1e6, 2), "steps": m.get("steps")}
        for k, _ in METRICS:
            for s in ("train", "test"):
                v = m[s].get(k)
                row[f"{s}_{k}"] = "" if v is None else round(v, 5)
        lines.append(row)
    with open(out_dir / "metrics_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(lines)
    md = [f"**{title}**", "", settings, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in lines]
    (out_dir / "metrics_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    a = parse_args()
    try:
        from .unet import load_arch_sizes
        ORDER[:0] = [n for n in load_arch_sizes(a.arch_config) if n not in ORDER]
    except Exception as e:  # ordering is cosmetic; never fail plotting over it
        print(f"[plot] could not read arch sizes for ordering ({e}); using name order")
    from .outdirs import find_group
    exp_dir = Path(a.group_dir) if a.group_dir else find_group(a.job_id, a.output_root)
    runs = load_runs(exp_dir, a.runs)
    if not runs:
        raise SystemExit(f"No finished runs (with metrics.json) in {exp_dir}")
    out = exp_dir / a.plots_name
    out.mkdir(exist_ok=True)
    labels, title, settings = describe(runs, exp_dir.name, pick_axis(runs, exp_dir.name, a.axis))
    print(f"[plot] {title}\n[plot] {settings}")
    bar_chart(runs, labels, title, settings, out / "metrics_bars.png")
    samples_grid(runs, labels, title, settings, out / "samples_grid.png")
    loss_curves(runs, labels, title, settings, out / "loss_curves.png")
    table(runs, labels, title, settings, out)
    print(f"[plot] wrote figures to {out}/")


if __name__ == "__main__":
    main()
