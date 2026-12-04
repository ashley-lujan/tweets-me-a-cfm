"""Download the Mario gameplay frames, subsample every Nth frame, resize, and split.

Usage (from the repo root):
    python -m src.prepare_data                                   # 64x64, box filter -> data/processed_64_box/
    python -m src.prepare_data --image_size 128                  # -> data/processed_128_box/
    python -m src.prepare_data --image_size 128 --resize_filter nearest   # -> data/processed_128_nearest/
    python -m src.prepare_data --source fake --n_fake 2000       # offline synthetic data for testing

Train on a folder with:  python -m src.train --data_dir data/processed_128_box ...

Only the FIRST run downloads from Hugging Face: the kept frames (every Nth, at their original
resolution) are cached in data/raw/, and later runs with other sizes / filters / splits reuse
that cache. --refresh_raw forces a fresh download.

Outputs (all under --out_dir, default data/processed_<size>_<filter>/):
    train.npy / test.npy    uint8 arrays, shape (N, H, W, 3)
    splits.csv              one row per kept frame: original index, block id, split
    summary.json            counts, settings, and the detected dataset schema

Why every Nth frame? The dataset is consecutive frames of gameplay, so neighbouring
frames are almost identical. Keeping every 10th frame removes most near-duplicates.

Why a *block* split instead of a random split? Even after subsampling, frame k and
frame k+1 (10 raw frames apart) still look alike. If one lands in train and the other in
test, the test set is not really "unseen". We cut the kept frames into contiguous blocks
(default 50 kept frames = 500 raw frames) and assign whole blocks to train or test.
See data/README.md for details.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

HF_DATASET = "FeiyanZhou/mario_data"
FILTERS = {"box": Image.BOX, "nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
           "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["hf", "fake"], default="hf")
    p.add_argument("--dataset", default=HF_DATASET, help="Hugging Face dataset id")
    p.add_argument("--hf_split", default=None,
                   help="HF split to use (default: every split the dataset has, concatenated in order)")
    p.add_argument("--image_column", default=None, help="Column holding the frames (auto-detected if omitted)")
    p.add_argument("--order_column", default=None,
                   help="Optional column to sort frames by before subsampling (e.g. a frame index). "
                        "Default keeps the dataset's own row order.")
    p.add_argument("--every", type=int, default=10, help="Keep every Nth frame")
    p.add_argument("--image_size", type=int, default=64, help="Frames are resized to image_size x image_size")
    p.add_argument("--resize_filter", choices=list(FILTERS), default="box",
                   help="Resampling filter. box (area average) and nearest keep pixel art crisp; "
                        "bicubic / lanczos / bilinear smooth it (bicubic was the old default)")
    p.add_argument("--test_frac", type=float, default=0.1)
    p.add_argument("--split_mode", choices=["block", "random"], default="block")
    p.add_argument("--block_size", type=int, default=50, help="Kept frames per block (block split only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_frames", type=int, default=None, help="Stop after this many *kept* frames (debugging)")
    p.add_argument("--no_streaming", action="store_true",
                   help="Download the full dataset instead of streaming it (needed if you pass --order_column)")
    p.add_argument("--n_fake", type=int, default=2000, help="Number of synthetic frames for --source fake")
    p.add_argument("--out_dir", default=None, help="Default: data/processed_<image_size>_<resize_filter>")
    p.add_argument("--raw_dir", default="data/raw", help="Where the full-resolution kept frames are cached")
    p.add_argument("--refresh_raw", action="store_true", help="Ignore the cache and download again")
    a = p.parse_args()
    if a.out_dir is None:
        a.out_dir = f"data/processed_{a.image_size}_{a.resize_filter}" + ("_fake" if a.source == "fake" else "")
    return a


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def _find_image_column(features) -> str:
    from datasets import Image as HFImage

    for name, feat in features.items():
        if isinstance(feat, HFImage):
            return name
    for guess in ("image", "img", "frame", "observation", "obs"):
        if guess in features:
            return guess
    raise ValueError(f"Could not find an image column in {list(features)}; pass --image_column")


def _to_pil(x) -> Image.Image:
    if isinstance(x, Image.Image):
        return x
    if isinstance(x, dict) and x.get("bytes") is not None:  # undecoded HF image
        import io
        return Image.open(io.BytesIO(x["bytes"]))
    arr = np.asarray(x)
    if arr.dtype != np.uint8:
        arr = (arr * 255).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)  # CHW -> HWC
    return Image.fromarray(arr.squeeze())


def _resize(frame: np.ndarray, size: int, filt: str) -> np.ndarray:
    img = Image.fromarray(frame).resize((size, size), FILTERS[filt])
    return np.asarray(img, dtype=np.uint8)


def iter_hf_frames(args, schema_out: dict):
    """Yield (original_index, PIL image) in dataset order, for every row."""
    from datasets import get_dataset_split_names, load_dataset

    splits = [args.hf_split] if args.hf_split else get_dataset_split_names(args.dataset)
    schema_out["hf_splits"] = splits
    streaming = not args.no_streaming and args.order_column is None
    offset = 0
    for split in splits:
        ds = load_dataset(args.dataset, split=split, streaming=streaming)
        features = ds.features
        schema_out.setdefault("features", {})[split] = {k: str(v) for k, v in (features or {}).items()}
        col = args.image_column or _find_image_column(features)
        schema_out["image_column"] = col
        if args.order_column:
            ds = ds.sort(args.order_column)
        print(f"[prepare_data] split={split} image_column={col} streaming={streaming}", flush=True)
        n = 0
        for i, row in enumerate(ds):
            yield offset + i, row[col]
            n += 1
        offset += n


def iter_fake_frames(args, schema_out: dict):
    """Synthetic 'side-scroller' frames: sky, ground, a few coloured blocks drifting left."""
    rng = np.random.default_rng(args.seed)
    schema_out["features"] = {"fake": "synthetic frames"}
    H = W = 128
    n_blocks = 6
    pos = rng.uniform(0, W, size=n_blocks)
    heights = rng.integers(40, 100, size=n_blocks)
    colours = rng.integers(0, 255, size=(n_blocks, 3))
    for i in range(args.n_fake * args.every):
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:] = (92, 148, 252)               # sky
        img[int(H * 0.8):] = (200, 76, 12)    # ground
        pos = (pos - 0.7) % W
        for b in range(n_blocks):
            x = int(pos[b])
            img[heights[b]:heights[b] + 10, x:x + 10] = colours[b]
        if i % 300 == 0:  # occasionally a new "level"
            colours = rng.integers(0, 255, size=(n_blocks, 3))
            heights = rng.integers(40, 100, size=n_blocks)
        yield i, Image.fromarray(img)


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------

def assign_splits(n: int, args) -> tuple[np.ndarray, np.ndarray]:
    """Return (block_id, is_test) arrays for n kept frames."""
    rng = np.random.default_rng(args.seed)
    if args.split_mode == "random":
        block = np.arange(n)
    else:
        block = np.arange(n) // args.block_size
    n_blocks = int(block.max()) + 1
    n_test_blocks = max(1, int(round(args.test_frac * n_blocks)))
    test_blocks = rng.choice(n_blocks, size=n_test_blocks, replace=False)
    is_test = np.isin(block, test_blocks)
    return block, is_test


def raw_cache_path(args) -> Path:
    """One cache file per (source, dataset, split, ordering, every, max_frames) combination."""
    key = [args.source, args.dataset.replace("/", "__") if args.source == "hf" else f"n{args.n_fake}",
           args.hf_split or "all", args.order_column or "roworder", args.image_column or "auto",
           f"every{args.every}", f"max{args.max_frames}" if args.max_frames else "full"]
    return Path(args.raw_dir) / ("frames_" + "_".join(key) + ".npz")


def load_kept_frames(args, schema: dict):
    """Every Nth frame at ORIGINAL resolution (RGB uint8), from the cache or from the source."""
    cache = raw_cache_path(args)
    if cache.exists() and not args.refresh_raw:
        z = np.load(cache, allow_pickle=True)
        frames = list(z["frames"]) if z["frames"].dtype == object else z["frames"]
        schema.update(json.loads(str(z["schema"])))
        print(f"[prepare_data] using cached frames {cache} ({len(frames)} frames, no download)", flush=True)
        return frames, z["kept_idx"]

    frames_iter = iter_hf_frames(args, schema) if args.source == "hf" else iter_fake_frames(args, schema)
    frames, kept_idx = [], []
    for orig_idx, raw in frames_iter:
        if orig_idx % args.every != 0:
            continue
        frames.append(np.asarray(_to_pil(raw).convert("RGB"), dtype=np.uint8))
        kept_idx.append(orig_idx)
        if len(kept_idx) % 1000 == 0:
            print(f"[prepare_data] kept {len(kept_idx)} frames (raw index {orig_idx})", flush=True)
        if args.max_frames and len(kept_idx) >= args.max_frames:
            break
    if not frames:
        raise RuntimeError("No frames were loaded")
    shapes = {f.shape for f in frames}
    stored = np.stack(frames) if len(shapes) == 1 else np.array(frames + [None], dtype=object)[:-1]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, frames=stored, kept_idx=np.array(kept_idx), schema=json.dumps(schema))
    print(f"[prepare_data] cached {len(frames)} full-resolution frames in {cache} "
          f"({sum(f.nbytes for f in frames) / 1e9:.2f} GB); later sizes/filters reuse it", flush=True)
    return frames, np.array(kept_idx)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    schema: dict = {}
    frames, kept_idx = load_kept_frames(args, schema)
    first_size = (frames[0].shape[1], frames[0].shape[0])  # (W, H)
    kept_imgs = [_resize(f, args.image_size, args.resize_filter) for f in frames]

    imgs = np.stack(kept_imgs)
    block, is_test = assign_splits(len(imgs), args)

    np.save(out / "train.npy", imgs[~is_test])
    np.save(out / "test.npy", imgs[is_test])

    with open(out / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kept_index", "original_index", "block", "split"])
        for k, (oi, b, t) in enumerate(zip(kept_idx, block, is_test)):
            w.writerow([k, int(oi), int(b), "test" if t else "train"])

    summary = {
        "source": args.source,
        "dataset": args.dataset if args.source == "hf" else "synthetic",
        "every": args.every,
        "image_size": args.image_size,
        "resize_filter": args.resize_filter,
        "original_frame_size_wh": list(first_size) if first_size else None,
        "split_mode": args.split_mode,
        "block_size": args.block_size if args.split_mode == "block" else 1,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "n_kept": int(len(imgs)),
        "n_train": int((~is_test).sum()),
        "n_test": int(is_test.sum()),
        "schema": schema,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # A small preview so you can eyeball what the model will see.
    preview = imgs[np.linspace(0, len(imgs) - 1, num=min(16, len(imgs))).astype(int)]
    from .grid import save_image_grid
    save_image_grid(preview, out / "preview.png", ncol=8)

    print(json.dumps({k: v for k, v in summary.items() if k != "schema"}, indent=2))
    print(f"[prepare_data] wrote {out}/train.npy, test.npy, splits.csv, summary.json, preview.png")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    main()
