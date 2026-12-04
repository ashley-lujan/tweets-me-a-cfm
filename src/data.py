"""Load the preprocessed Mario frames made by src/prepare_data.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_split(data_dir: str | Path, split: str) -> np.ndarray:
    """uint8 array (N, H, W, 3)."""
    path = Path(data_dir) / f"{split}.npy"
    if not path.exists():
        have = sorted(str(d) for d in Path("data").glob("processed*") if (d / "train.npy").exists())
        raise FileNotFoundError(
            f"{path} not found. Build it with `sbatch jobs/prepare_data.sh` (see data/README.md), or point "
            f"--data_dir at an existing folder: {', '.join(have) if have else 'none found under data/'}")
    return np.load(path)


def data_info(data_dir: str | Path) -> dict:
    """image size / filter / counts from the folder's summary.json (empty dict if missing)."""
    import json

    p = Path(data_dir) / "summary.json"
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    return {k: s.get(k) for k in ("image_size", "resize_filter", "every", "n_train", "n_test")}


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W,3) numpy -> uint8 (N,3,H,W) tensor. Kept as uint8 (4x smaller than float) so
    a large or high-resolution dataset fits in GPU/CPU memory; batches are converted by to_float."""
    return torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).contiguous()


def to_float(x: torch.Tensor) -> torch.Tensor:
    """uint8 images -> float in [-1, 1] (no-op for tensors that are already float)."""
    return x.float().div(127.5).sub(1.0) if x.dtype == torch.uint8 else x


class InfiniteLoader:
    """Random float minibatches from a uint8 tensor held entirely on the GPU.

    As uint8, ~25k frames are ~0.3 GB at 64x64 and ~1.2 GB at 128x128, so keeping them on the
    device is far faster than a DataLoader with workers.
    """

    def __init__(self, data: torch.Tensor, batch_size: int, seed: int = 0, hflip: bool = False):
        self.data = data
        self.bs = batch_size
        self.hflip = hflip
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def __iter__(self):
        return self

    def __next__(self) -> torch.Tensor:
        idx = torch.randint(0, self.data.shape[0], (self.bs,), generator=self.g).to(self.data.device)
        x = to_float(self.data[idx])
        if self.hflip:
            flip = torch.rand(self.bs, generator=self.g).to(x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x
