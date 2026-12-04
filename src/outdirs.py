"""Where runs live on disk.

    <output_root>/output/<kind>/<kind>_<axis>_<job id>/<model>/      (smoke and sweep jobs)
    <output_root>/output/single/single_<job id>/<model>/              (jobs/train_single.sh, plain python)

<output_root> is a command-line argument (--output_root) everywhere, defaulting to
$CFM_OUTPUT_ROOT (set it in jobs/cluster.env) or else the repo folder. Every job gets its own
folder named after its SLURM job id, so a new job never touches an older one. Resuming is
explicit: give the job id (jobs/resume.sh) or a model folder (src/train.py --resume_dir).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AXES = ("arch", "path", "coupling", "ema")


def default_output_root() -> str:
    return os.environ.get("CFM_OUTPUT_ROOT") or str(REPO)


def output_dir(output_root: str | None = None) -> Path:
    return Path(output_root or default_output_root()) / "output"


def job_id() -> str:
    """SLURM array job id (shared by every model of a sweep), else the job id, else a local timestamp."""
    return (os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
            or "local" + time.strftime("%Y%m%d-%H%M%S"))


def group_dir(kind: str, axis: str | None, jid: str, output_root: str | None = None) -> Path:
    name = f"{kind}_{axis}_{jid}" if axis else f"{kind}_{jid}"
    return output_dir(output_root) / kind / name


def find_group(jid: str, output_root: str | None = None) -> Path:
    """Find the folder of a smoke/sweep/single job from its job id."""
    hits = sorted(output_dir(output_root).glob(f"*/*_{jid}"))
    if not hits:
        raise SystemExit(f"No job folder ending in _{jid} under {output_dir(output_root)}/*/ "
                         f"(wrong --output_root?)")
    if len(hits) > 1:
        raise SystemExit(f"Job id {jid} matches several folders: {[str(h) for h in hits]}")
    return hits[0]


def axis_from_group(name: str) -> str | None:
    """smoke_arch_1234 -> arch, sweep_ema_99 -> ema, single_5 -> None."""
    m = re.match(r"^(?:smoke|sweep)_(" + "|".join(AXES) + r")_", name)
    return m.group(1) if m else None


def main():
    """Tiny CLI for the bash job scripts:  python -m src.outdirs find <job_id> [--output_root DIR]"""
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["find"])
    p.add_argument("job_id")
    p.add_argument("--output_root", default=None)
    a = p.parse_args()
    print(find_group(a.job_id, a.output_root))


if __name__ == "__main__":
    main()
