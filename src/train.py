"""Train ONE flow matching model on the Mario frames.

All four experiment axes are command-line flags:
    --arch       any size name in configs/arch_sizes.yaml (U-Net size, see configs/README.md)
    --path       linear | cosine | vp            (probability path, see src/flow.py)
    --coupling   independent | ot                (noise/data pairing, see src/flow.py)
    --ema_decay  float, 0 = off (e.g. 0, 0.999, 0.9999)

Example:
    python -m src.train --experiment arch --run_name small --arch small --steps 20000

Outputs go to $CFM_OUTPUT_DIR/<experiment>/<run_name>/ (jobs/env.sh points this at your
CHPC scratch space and links it as ./outputs):
    config.json, ckpt.pt (full resumable checkpoint: weights, EMA, optimiser),
    model_final.pt (just the final sampling weights + config), log.csv (loss curve), progress/step_XXXXXX.png,
    and at the end metrics.json + samples_5.png via src/evaluate.py.

If ckpt.pt already exists in the run directory, training resumes from it. This makes it
safe to resubmit a job that hit the SLURM time limit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import InfiniteLoader, load_split, to_tensor
from .flow import EMA, build_path, cfm_loss, sample, to_uint8
from .unet import DEFAULT_ARCH_CONFIG, build_unet, count_params, resolve_arch


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # bookkeeping
    p.add_argument("--experiment", default="default", help="Groups runs: outputs/<experiment>/<run_name>")
    p.add_argument("--run_name", default=None, help="Defaults to a name built from the settings")
    p.add_argument("--name_by", choices=["arch", "path", "coupling", "ema"], default=None,
                   help="If --run_name is not given, name the run after this axis's value (used by the smoke jobs)")
    p.add_argument("--runs_dir", default=os.environ.get("CFM_OUTPUT_DIR", "outputs"),
                   help="Root output folder (default: $CFM_OUTPUT_DIR, set by jobs/env.sh to your scratch space)")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--seed", type=int, default=0)
    # ---- the four experiment axes ----
    p.add_argument("--arch", default="small", help="A size NAME from --arch_config (see configs/README.md)")
    p.add_argument("--arch_config", default=DEFAULT_ARCH_CONFIG, help="YAML file of named U-Net sizes")
    p.add_argument("--path", choices=["linear", "cosine", "vp"], default="linear")
    p.add_argument("--coupling", choices=["independent", "uniform", "ot"], default="independent")
    p.add_argument("--ema_decay", type=float, default=0.999, help="0 disables EMA")
    p.add_argument("--no_ema_warmup", action="store_true")
    # path option
    p.add_argument("--sigma_min", type=float, default=0.0, help="Linear path only: noise left at t=1")
    # optimisation
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--hflip", action="store_true", help="Random horizontal flips (off: Mario runs left->right)")
    p.add_argument("--no_amp", action="store_true", help="Disable bf16 autocast on GPU")
    # logging / sampling
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--val_every", type=int, default=1000, help="Also logs test-set loss for loss curves")
    p.add_argument("--sample_every", type=int, default=2000)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--sample_steps", type=int, default=50, help="ODE steps (midpoint) when sampling")
    # final evaluation
    p.add_argument("--n_gen", type=int, default=2000, help="Generated images for final FID/KID")
    p.add_argument("--no_fid", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    a = p.parse_args(argv)
    if a.coupling == "uniform":
        a.coupling = "independent"
    resolve_arch(a.arch, a.arch_config)  # fail fast on an unknown size name, before loading data
    if a.run_name is None and a.name_by:
        a.run_name = {"arch": a.arch, "path": a.path, "coupling": a.coupling, "ema": f"{a.ema_decay:g}"}[a.name_by]
    if a.run_name is None:
        a.run_name = f"{a.arch}_{a.path}_{a.coupling}_ema{a.ema_decay:g}"
    return a


def build_model_from_cfg(cfg: dict):
    """Rebuild the network from a run's config. Uses the size settings saved in the run
    (cfg["arch_params"]), so it still works if the YAML is edited later."""
    return build_unet(cfg["arch_params"], cfg["image_size"])


def save_grid(imgs_u8: np.ndarray, path: Path, ncol: int = 8):
    rows = []
    for i in range(0, len(imgs_u8), ncol):
        row = list(imgs_u8[i:i + ncol])
        row += [np.zeros_like(imgs_u8[0])] * (ncol - len(row))
        rows.append(np.concatenate(row, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = Path(args.runs_dir) / args.experiment / args.run_name
    (run_dir / "progress").mkdir(parents=True, exist_ok=True)

    # ---- data ----
    train = to_tensor(load_split(args.data_dir, "train")).to(device)
    test = to_tensor(load_split(args.data_dir, "test")).to(device)
    image_size = train.shape[-1]
    loader = InfiniteLoader(train, args.batch_size, seed=args.seed, hflip=args.hflip)
    print(f"[train] device={device} train={tuple(train.shape)} test={tuple(test.shape)}", flush=True)

    # ---- model ----
    cfg = vars(args) | {"image_size": image_size, "arch_params": resolve_arch(args.arch, args.arch_config)}
    model = build_model_from_cfg(cfg).to(device)
    cfg["params"] = count_params(model)
    print(f"[train] arch={args.arch} params={cfg['params'] / 1e6:.2f}M path={args.path} "
          f"coupling={args.coupling} ema_decay={args.ema_decay}", flush=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    path = build_path(args.path, args.sigma_min)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))
    ema = EMA(model, args.ema_decay, warmup=not args.no_ema_warmup) if args.ema_decay > 0 else None

    # ---- resume ----
    step = 0
    ckpt_path = run_dir / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        old = ck.get("cfg", {})
        changed = [k for k in ("arch_params", "path", "coupling", "ema_decay", "image_size")
                   if k in old and old[k] != cfg[k]]
        if changed:
            raise SystemExit(
                f"{run_dir} already holds a run with different settings ({', '.join(changed)}), so it can't "
                f"be resumed with these. Use another --run_name / --experiment, or delete that folder.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        step = ck["step"]
        print(f"[train] resumed from step {step}", flush=True)

    def save_ckpt():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None, "step": step, "cfg": cfg}, ckpt_path)

    eval_model = lambda: ema.model if ema is not None else model  # noqa: E731

    log_f = open(run_dir / "log.csv", "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "train_loss", "test_loss", "lr", "sec_per_step"])

    model.train()
    running, n_running, t0 = 0.0, 0, time.time()
    while step < args.steps:
        x1 = next(loader)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = cfm_loss(model, x1, path, args.coupling)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        if ema is not None:
            ema.update(model)
        step += 1
        running += loss.item()
        n_running += 1

        if not math.isfinite(loss.item()):
            raise RuntimeError(f"loss became {loss.item()} at step {step}")

        if step % args.log_every == 0 or step == args.steps:
            test_loss = ""
            if step % args.val_every == 0 or step == args.steps:
                from .evaluate import eval_fm_loss
                test_loss = eval_fm_loss(eval_model(), test, path, args.coupling, device, max_n=1000)
                model.train()
            sps = (time.time() - t0) / n_running
            log.writerow([step, running / n_running, test_loss, sched.get_last_lr()[0], sps])
            log_f.flush()
            tl = f" test_loss={test_loss:.4f}" if test_loss != "" else ""
            print(f"[train] step {step}/{args.steps} loss={running / n_running:.4f}{tl} "
                  f"({sps:.3f}s/step)", flush=True)
            running, n_running, t0 = 0.0, 0, time.time()

        if step % args.sample_every == 0 or step == args.steps:
            imgs = sample(eval_model(), 16, (3, image_size, image_size), path,
                          steps=args.sample_steps, device=device, seed=0)
            save_grid(to_uint8(imgs), run_dir / "progress" / f"step_{step:06d}.png")
            model.train()

        if step % args.ckpt_every == 0 or step == args.steps:
            save_ckpt()

    log_f.close()
    save_ckpt()
    # Small inference-only file: just the weights you'd sample with (EMA if enabled) + config.
    torch.save({"cfg": cfg, "weights": "ema" if ema is not None else "raw",
                "state_dict": eval_model().state_dict()}, run_dir / "model_final.pt")
    print(f"[train] done. run dir: {run_dir}", flush=True)

    if not args.skip_eval:
        from .evaluate import evaluate_run
        evaluate_run(run_dir, model=eval_model(), no_fid=args.no_fid, device=device)


if __name__ == "__main__":
    main()
