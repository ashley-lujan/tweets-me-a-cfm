"""Train ONE flow matching model on the Mario frames.

All four experiment axes are command-line flags:
    --arch       any size name in configs/arch_sizes.yaml (U-Net size, see configs/README.md)
    --path       linear | cosine | vp            (probability path, see src/flow.py)
    --coupling   independent | ot                (noise/data pairing, see src/flow.py)
    --ema_decay  float, 0 = off (e.g. 0, 0.999, 0.9999)

Every training run gets a NEW folder (see src/outdirs.py):
    <output_root>/output/single/single_<job id>/<run_name>/      by default
    --run_dir DIR                                                 exact folder (the smoke/sweep jobs set this)
It refuses to start in a folder that already holds a trained model.

Resuming is explicit:
    python -m src.train --resume_dir output/sweep/sweep_arch_1234/large [--steps 40000]
reloads that model's saved settings and checkpoint and keeps training in the same folder, up to
--steps (default: the steps it was started with). jobs/resume.sh does this from a job id.

Each run folder holds: config.json, ckpt.pt (full checkpoint: weights, EMA, optimiser),
model_final.pt (final sampling weights + config), log.csv (loss curve), progress/step_XXXXXX.png,
and at the end metrics.json + samples_5.png via src/evaluate.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from .data import InfiniteLoader, load_split, to_tensor
from .grid import save_image_grid
from .flow import EMA, build_path, cfm_loss, sample, to_uint8
from .outdirs import group_dir, job_id
from .unet import DEFAULT_ARCH_CONFIG, build_unet, count_params, resolve_arch


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # bookkeeping
    p.add_argument("--output_root", default=None,
                   help="Parent folder of output/ (default: $CFM_OUTPUT_ROOT, else the repo folder)")
    p.add_argument("--run_name", default=None, help="Model folder name (default: built from the settings)")
    p.add_argument("--run_dir", default=None,
                   help="Exact folder for this NEW run (default: <output_root>/output/single/single_<job id>/<run_name>)")
    p.add_argument("--resume_dir", default=None,
                   help="Continue the model in this folder with its saved settings (only --steps and the "
                        "logging/eval flags may change)")
    p.add_argument("--data_dir", default="data/processed_64_box",
                   help="A folder made by src.prepare_data, e.g. data/processed_128_box (its image size sets the model's)")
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
    p.add_argument("--steps", type=int, default=None, help="Total training steps (default 20000; "
                   "with --resume_dir: the run's original target)")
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
    if a.resume_dir:
        # Which flags were typed explicitly? (re-parse with every default suppressed)
        for act in p._actions:
            act.default = argparse.SUPPRESS
        given = set(vars(p.parse_args(argv)))
        return resume_args(a, given)
    if a.steps is None:
        a.steps = 20000
    if a.coupling == "uniform":
        a.coupling = "independent"
    resolve_arch(a.arch, a.arch_config)  # fail fast on an unknown size name, before loading data
    if a.run_name is None:
        a.run_name = f"{a.arch}_{a.path}_{a.coupling}_ema{a.ema_decay:g}"
    if a.run_dir is None:
        a.run_dir = str(group_dir("single", None, job_id(), a.output_root) / a.run_name)
    if (Path(a.run_dir) / "ckpt.pt").exists():
        raise SystemExit(f"{a.run_dir} already holds a trained model. New runs never reuse a folder: pick "
                         f"another --run_dir / --run_name, or continue that model with --resume_dir {a.run_dir}")
    return a


# Settings a resumed run ALWAYS takes from its saved config.json (changing them mid-run would
# silently mix two different models). Everything else (steps, logging, eval flags) also comes
# from the saved config unless you pass it again explicitly.
FROZEN = ["arch", "arch_config", "arch_params", "path", "coupling", "ema_decay", "no_ema_warmup", "sigma_min",
          "batch_size", "lr", "warmup_steps", "grad_clip", "hflip", "no_amp", "seed", "data_dir", "run_name"]


def resume_args(a, given: set):
    run_dir = Path(a.resume_dir)
    cfg_path = run_dir / "config.json"
    if not (run_dir / "ckpt.pt").exists() or not cfg_path.exists():
        raise SystemExit(f"--resume_dir {run_dir}: no ckpt.pt / config.json there, nothing to resume")
    saved = json.loads(cfg_path.read_text())
    ignored = sorted(k for k in given if k in FROZEN)
    if ignored:
        print(f"[train] --resume_dir: ignoring {ignored}; a resumed model keeps its saved settings", flush=True)
    for k, v in vars(a).items():
        if k in saved and (k in FROZEN or k not in given) and k not in ("resume_dir", "run_dir", "output_root"):
            setattr(a, k, saved[k])
    a.run_dir = str(run_dir)
    a.saved_arch_params = saved.get("arch_params")
    return a


def build_model_from_cfg(cfg: dict):
    """Rebuild the network from a run's config. Uses the size settings saved in the run
    (cfg["arch_params"]), so it still works if the YAML is edited later."""
    return build_unet(cfg["arch_params"], cfg["image_size"])


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = Path(args.run_dir)
    (run_dir / "progress").mkdir(parents=True, exist_ok=True)
    print(f"[train] run folder: {run_dir}", flush=True)

    # ---- data ----
    train = to_tensor(load_split(args.data_dir, "train")).to(device)
    test = to_tensor(load_split(args.data_dir, "test")).to(device)
    image_size = train.shape[-1]
    loader = InfiniteLoader(train, args.batch_size, seed=args.seed, hflip=args.hflip)
    print(f"[train] device={device} train={tuple(train.shape)} test={tuple(test.shape)}", flush=True)

    # ---- model ----
    arch_params = getattr(args, "saved_arch_params", None) or resolve_arch(args.arch, args.arch_config)
    cfg = {k: v for k, v in vars(args).items() if k != "saved_arch_params"}
    cfg |= {"image_size": image_size, "arch_params": arch_params, "group": run_dir.parent.name}
    model = build_model_from_cfg(cfg).to(device)
    cfg["params"] = count_params(model)
    print(f"[train] arch={args.arch} params={cfg['params'] / 1e6:.2f}M path={args.path} "
          f"coupling={args.coupling} ema_decay={args.ema_decay}", flush=True)

    path = build_path(args.path, args.sigma_min)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))
    ema = EMA(model, args.ema_decay, warmup=not args.no_ema_warmup) if args.ema_decay > 0 else None

    # ---- resume (only with --resume_dir) ----
    step = 0
    ckpt_path = run_dir / "ckpt.pt"
    if args.resume_dir:
        ck = torch.load(ckpt_path, map_location=device)
        if ck["step"] > args.steps:
            raise SystemExit(f"{run_dir} is already at step {ck['step']}, past --steps {args.steps}; "
                             f"pass a larger --steps to train it further.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        step = ck["step"]
        if step == args.steps:
            print(f"[train] already at step {step}: nothing to train, re-evaluating", flush=True)
        else:
            print(f"[train] resumed from step {step}, training to {args.steps}", flush=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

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
            save_image_grid(to_uint8(imgs), run_dir / "progress" / f"step_{step:06d}.png", ncol=8)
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
