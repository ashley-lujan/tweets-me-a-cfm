"""Download the Mario gameplay frames, subsample every Nth frame, resize, and split.

Usage (from the repo root):
    python -m src.prepare_data                                   # 64x64, box filter -> data/processed_64_box/
    python -m src.prepare_data --image_size 128                  # -> data/processed_128_box/
    python -m src.prepare_data --image_size 128 --resize_filter nearest   # -> data/processed_128_nearest/
    python -m src.prepare_data --source fake --n_fake 2000       # offline synthetic data for testing

Train on a folder with:  python -m src.train --data_dir data/processed_128_box ...

Only the FIRST run downloads from Hugging Face: the kept frames (every Nth, at their original
resolution) are cached in data/raw/ in small files as they arrive, and later runs with other
sizes / filters / splits reuse that cache. If a job dies part-way:
  * the output folder already holds a usable dataset of the frames processed so far
    (train/test .npy, splits.csv, summary.json are rewritten every --save_every frames);
  * rerunning continues the download after the last cached frame;
  * --cached_only builds the data from what was downloaded, without downloading more.
--refresh_raw deletes the cache and downloads again.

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
    p.add_argument("--refresh_raw", action="store_true", help="Delete the cache and download everything again")
    p.add_argument("--cached_only", action="store_true",
                   help="Never download: build the data from whatever is already cached in --raw_dir, "
                        "even if an earlier download stopped part-way")
    p.add_argument("--save_every", type=int, default=2000,
                   help="Rewrite train/test/splits.csv every N kept frames, so a killed job leaves usable data")
    a = p.parse_args()
    a.save_every = max(SHARD, -(-a.save_every // SHARD) * SHARD)  # whole cache files, see SHARD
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


def iter_hf_frames(args, schema_out: dict, start: int = 0):
    """Yield (original_index, raw image) in dataset order for every row with index >= start.

    Images are NOT decoded here (decode=False), so rows that are skipped (not every Nth, or
    already cached) cost no decoding time or memory; _to_pil decodes only the kept ones.
    """
    from datasets import Image as HFImage, get_dataset_split_names, load_dataset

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
        if features is not None and isinstance(features.get(col), HFImage):
            ds = ds.cast_column(col, HFImage(decode=False))
        print(f"[prepare_data] split={split} image_column={col} streaming={streaming}"
              + (f", skipping to raw index {start}" if start > offset else ""), flush=True)
        n = 0
        for i, row in enumerate(ds):
            n += 1
            if offset + i < start:
                continue
            yield offset + i, row[col]
        offset += n


def iter_fake_frames(args, schema_out: dict, start: int = 0):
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
        if i >= start:
            yield i, Image.fromarray(img)


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------

def assign_splits(n: int, args) -> tuple[np.ndarray, np.ndarray]:
    """Return (block_id, is_test) arrays for n kept frames.

    Each block is test with probability test_frac, decided by the seed and the block's position
    only. So adding more frames never moves an existing frame between train and test: a partial
    dataset (job killed halfway) has the same split as the start of the full one.
    """
    block = np.arange(n) if args.split_mode == "random" else np.arange(n) // args.block_size
    n_blocks = int(block.max()) + 1
    u = np.random.default_rng(args.seed).random(n_blocks)  # first k draws don't depend on n_blocks
    test_blocks = u < args.test_frac
    if not test_blocks.any():  # tiny datasets: make sure there is at least one test block
        test_blocks[int(np.argmin(u))] = True
    return block, test_blocks[block]


SHARD = 500  # frames per cache file; at most one shard is held in memory while downloading


def raw_cache_dir(args) -> Path:
    """One cache folder per (source, dataset, split, ordering, every) combination."""
    key = [args.source, args.dataset.replace("/", "__") if args.source == "hf" else f"n{args.n_fake}",
           args.hf_split or "all", args.order_column or "roworder", args.image_column or "auto",
           f"every{args.every}"]
    return Path(args.raw_dir) / ("frames_" + "_".join(key))


def _atomic_save(path: Path, save_fn):
    """Write to a temp file and rename, so a job killed mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        save_fn(f)
    os.replace(tmp, path)


def _save_shard(path: Path, frames: list, idx: list):
    shapes = {f.shape for f in frames}
    arr = np.stack(frames) if len(shapes) == 1 else np.array(frames + [None], dtype=object)[:-1]
    _atomic_save(path, lambda f: np.savez(f, frames=arr, kept_idx=np.array(idx)))


def iter_kept_frames(args, schema: dict):
    """Yield (original_index, RGB uint8 frame at ORIGINAL resolution) for every Nth frame.

    Frames are cached in data/raw/<key>/shard_XXXXX.npz (SHARD frames each) as they download.
      * done.json present        -> the download finished; read the cache, no network.
      * shards but no done.json  -> an earlier job stopped part-way; read the cached shards, then
                                    continue downloading after the last cached frame
                                    (or stop there with --cached_only).
    """
    import shutil

    cache = raw_cache_dir(args)
    if args.refresh_raw and cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
    done = cache / "done.json"
    if (cache / "schema.json").exists():
        schema.update(json.loads((cache / "schema.json").read_text()))

    n, last = 0, -1
    shards = sorted(cache.glob("shard_*.npz"))
    if shards:
        state = "complete" if done.exists() else "PARTIAL"
        print(f"[prepare_data] reading {state} cache {cache} ({len(shards)} files)", flush=True)
    for shard in shards:
        z = np.load(shard, allow_pickle=True)
        for oi, fr in zip(z["kept_idx"].tolist(), z["frames"]):
            yield oi, fr
            n, last = n + 1, oi
            if args.max_frames and n >= args.max_frames:
                return
    if done.exists() or args.cached_only:
        if n == 0:
            raise SystemExit(f"--cached_only: no cached frames in {cache}")
        if not done.exists():
            print(f"[prepare_data] --cached_only: using the {n} frames downloaded so far (up to raw index "
                  f"{last}); rerun without --cached_only to download the rest", flush=True)
        return

    if n:
        print(f"[prepare_data] resuming download after raw index {last} ({n} frames already cached)", flush=True)
    frames_iter = (iter_hf_frames if args.source == "hf" else iter_fake_frames)(args, schema, start=last + 1)
    buf, buf_idx, shard_no = [], [], len(shards)

    def flush():
        nonlocal buf, buf_idx, shard_no
        if buf:
            if not (cache / "schema.json").exists():
                (cache / "schema.json").write_text(json.dumps(schema))
            _save_shard(cache / f"shard_{shard_no:05d}.npz", buf, buf_idx)
            buf, buf_idx, shard_no = [], [], shard_no + 1

    for orig_idx, raw in frames_iter:
        if orig_idx % args.every != 0:
            continue
        frame = np.asarray(_to_pil(raw).convert("RGB"), dtype=np.uint8)
        buf.append(frame)
        buf_idx.append(orig_idx)
        n += 1
        if len(buf) == SHARD:
            flush()  # before yielding, so a checkpoint never holds frames the cache doesn't have
        yield orig_idx, frame
        if n % 1000 == 0:
            print(f"[prepare_data] kept {n} frames (raw index {orig_idx})", flush=True)
        if args.max_frames and n >= args.max_frames:
            flush()
            return  # max_frames is a debugging limit: don't mark the cache complete
    flush()
    if n == 0:
        raise RuntimeError("No frames were loaded")
    done.write_text(json.dumps({"n": n}))
    print(f"[prepare_data] download complete: {n} frames cached in {cache}", flush=True)


def write_outputs(args, out: Path, kept_imgs: list, kept_idx: list, first_size, schema: dict, complete: bool):
    """Write train/test .npy, splits.csv, summary.json and preview.png for the frames so far.
    Every file is written atomically, so a usable dataset exists even if the job is killed."""
    imgs = np.stack(kept_imgs)
    idx = np.array(kept_idx)
    block, is_test = assign_splits(len(imgs), args)

    _atomic_save(out / "train.npy", lambda f: np.save(f, imgs[~is_test]))
    _atomic_save(out / "test.npy", lambda f: np.save(f, imgs[is_test]))
    rows = ["kept_index,original_index,block,split"]
    rows += [f"{k},{int(oi)},{int(b)},{'test' if t else 'train'}" for k, (oi, b, t) in enumerate(zip(idx, block, is_test))]
    _atomic_save(out / "splits.csv", lambda f: f.write(("\n".join(rows) + "\n").encode()))

    summary = {
        "complete": complete,
        "source": args.source,
        "dataset": args.dataset if args.source == "hf" else "synthetic",
        "every": args.every,
        "image_size": args.image_size,
        "resize_filter": args.resize_filter,
        "original_frame_size_wh": list(first_size) if first_size else None,
        "last_original_index": int(idx[-1]),
        "split_mode": args.split_mode,
        "block_size": args.block_size if args.split_mode == "block" else 1,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "n_kept": int(len(imgs)),
        "n_train": int((~is_test).sum()),
        "n_test": int(is_test.sum()),
        "schema": schema,
    }
    _atomic_save(out / "summary.json", lambda f: f.write(json.dumps(summary, indent=2).encode()))

    from .grid import save_image_grid
    preview = imgs[np.linspace(0, len(imgs) - 1, num=min(16, len(imgs))).astype(int)]
    save_image_grid(preview, out / "preview.png", ncol=8)
    return summary


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    schema: dict = {}
    kept_imgs, kept_idx, first_size = [], [], None
    for orig_idx, frame in iter_kept_frames(args, schema):
        first_size = first_size or (frame.shape[1], frame.shape[0])  # (W, H)
        kept_imgs.append(_resize(frame, args.image_size, args.resize_filter))  # small: keep only this
        kept_idx.append(orig_idx)
        if len(kept_idx) % args.save_every == 0:
            s = write_outputs(args, out, kept_imgs, kept_idx, first_size, schema, complete=False)
            print(f"[prepare_data] checkpoint: {out} now has {s['n_train']} train / {s['n_test']} test "
                  f"frames (usable already)", flush=True)
    if not kept_idx:
        raise SystemExit("No frames to write")

    # "complete" = every frame of the dataset is in here (not a killed / --cached_only / --max_frames run)
    complete = (raw_cache_dir(args) / "done.json").exists() and not (args.max_frames and len(kept_idx) >= args.max_frames)
    summary = write_outputs(args, out, kept_imgs, kept_idx, first_size, schema, complete=complete)
    if not complete:
        print("[prepare_data] NOTE: built from part of the dataset (summary.json has \"complete\": false)", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "schema"}, indent=2))
    print(f"[prepare_data] wrote {out}/train.npy, test.npy, splits.csv, summary.json, preview.png")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    main()
