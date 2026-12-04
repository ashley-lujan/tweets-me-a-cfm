"""Compute final metrics for one trained model and save 5 example images.

Usage:
    python -m src.evaluate --run_dir output/sweep/sweep_arch_1234/small [--n_gen 2000] [--no_fid]

Writes into the run directory:
    metrics.json    {"train": {...}, "test": {...}, "params": ..., ...}
    samples_5.npy   5 generated images (uint8) with a fixed seed, used by src/plot.py
    samples_5.png   the same 5 images side by side

Metrics (each computed against the TRAIN split and against the TEST split):
    fm_loss  conditional flow matching loss on real images (same path + coupling as training).
             Good for spotting over-fitting (train << test), but NOT comparable across
             different --path or --coupling settings, because the regression target changes.
    fid      Frechet Inception Distance between generated images and real images (lower is
             better). Biased upward for small sample counts, so compare runs at the same n_gen.
    kid      Kernel Inception Distance (lower is better). Unbiased, so more trustworthy than
             FID with only a few thousand images.
    FID/KID vs. train measures "does it look like the training data", FID/KID vs. test
    measures "does it look like held-out frames". A model that memorises training frames
    scores much better on train than on test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import data_info, load_split, to_float, to_tensor
from .grid import save_image_grid
from .flow import build_path, cfm_loss, sample, to_uint8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--n_gen", type=int, default=None, help="Generated images for FID/KID (default: from training args)")
    p.add_argument("--sample_steps", type=int, default=None)
    p.add_argument("--no_fid", action="store_true", help="Skip FID/KID (e.g. if Inception weights cannot download)")
    p.add_argument("--no_ema", action="store_true", help="Evaluate the raw weights instead of the EMA weights")
    return p.parse_args()


@torch.no_grad()
def eval_fm_loss(model, data: torch.Tensor, path, coupling: str, device, batch_size=256, max_n=5000, seed=1234):
    """Average CFM loss with fixed noise / t so numbers are comparable between checkpoints."""
    g = torch.Generator(device=device).manual_seed(seed)
    data = data[:max_n]
    total, count = 0.0, 0
    for i in range(0, data.shape[0], batch_size):
        x1 = to_float(data[i:i + batch_size].to(device))
        loss = cfm_loss(model, x1, path, coupling, generator=g)
        total += loss.item() * x1.shape[0]
        count += x1.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def inception_metrics(fake_u8: np.ndarray, real_u8: np.ndarray, device) -> dict:
    """FID and KID between two uint8 (N,H,W,3) arrays using torchmetrics."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    subset = max(2, min(1000, len(fake_u8), len(real_u8)))
    fid = FrechetInceptionDistance(feature=2048).to(device)
    kid = KernelInceptionDistance(subset_size=subset).to(device)

    def feed(arr, real):
        for i in range(0, len(arr), 250):
            x = torch.from_numpy(arr[i:i + 250]).permute(0, 3, 1, 2).to(device)  # uint8 B,3,H,W
            fid.update(x, real=real)
            kid.update(x, real=real)

    feed(real_u8, True)
    feed(fake_u8, False)
    kid_mean, kid_std = kid.compute()
    return {"fid": float(fid.compute()), "kid": float(kid_mean), "kid_std": float(kid_std)}


def evaluate_run(run_dir, model=None, n_gen=None, sample_steps=None, no_fid=False, use_ema=True, device=None):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_gen = n_gen or cfg.get("n_gen", 2000)
    sample_steps = sample_steps or cfg.get("sample_steps", 50)

    if model is None:
        from .train import build_model_from_cfg

        model = build_model_from_cfg(cfg).to(device)
        ckpt = torch.load(run_dir / "ckpt.pt", map_location=device)
        key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
        model.load_state_dict(ckpt[key]["model"] if key == "ema" else ckpt["model"])
    model.eval()

    path = build_path(cfg["path"], cfg.get("sigma_min", 0.0))
    train_u8 = load_split(cfg["data_dir"], "train")
    test_u8 = load_split(cfg["data_dir"], "test")
    img_shape = (3, train_u8.shape[1], train_u8.shape[2])

    metrics = {"train": {}, "test": {}}
    for split, arr in (("train", train_u8), ("test", test_u8)):
        metrics[split]["fm_loss"] = eval_fm_loss(model, to_tensor(arr), path, cfg["coupling"], device)
        print(f"[evaluate] {split} fm_loss = {metrics[split]['fm_loss']:.4f}", flush=True)

    # 5 fixed-seed images for the comparison grid
    five = to_uint8(sample(model, 5, img_shape, path, steps=sample_steps, device=device, seed=0))
    np.save(run_dir / "samples_5.npy", five)
    save_image_grid(five, run_dir / "samples_5.png", ncol=5)

    if not no_fid:
        print(f"[evaluate] generating {n_gen} images for FID/KID ...", flush=True)
        fake = to_uint8(sample(model, n_gen, img_shape, path, steps=sample_steps, device=device, seed=1))
        rng = np.random.default_rng(0)
        for split, arr in (("train", train_u8), ("test", test_u8)):
            real = arr[rng.choice(len(arr), size=min(n_gen, len(arr)), replace=False)]
            try:
                metrics[split].update(inception_metrics(fake, real, device))
            except Exception as e:  # most often: Inception weights could not be downloaded
                print(f"[evaluate] FID/KID failed ({e!r}); rerun with network access or pass --no_fid", flush=True)
                break
            print(f"[evaluate] {split} fid = {metrics[split]['fid']:.2f}  kid = {metrics[split]['kid']:.4f}", flush=True)

    metrics.update({
        "run_name": cfg["run_name"], "group": cfg.get("group"),
        "arch": cfg["arch"], "arch_params": cfg.get("arch_params"), "path": cfg["path"], "coupling": cfg["coupling"], "ema_decay": cfg["ema_decay"],
        "image_size": cfg.get("image_size"), "data_dir": cfg.get("data_dir"),
        "resize_filter": data_info(cfg["data_dir"]).get("resize_filter"),
        "params": cfg.get("params"), "steps": cfg["steps"], "n_gen": n_gen, "sample_steps": sample_steps,
        "evaluated_weights": "ema" if use_ema and cfg["ema_decay"] > 0 else "raw",
    })
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[evaluate] wrote {run_dir / 'metrics.json'}", flush=True)
    return metrics


def main():
    a = parse_args()
    evaluate_run(a.run_dir, n_gen=a.n_gen, sample_steps=a.sample_steps, no_fid=a.no_fid, use_ema=not a.no_ema)


if __name__ == "__main__":
    main()
