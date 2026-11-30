"""Load the preprocessed Mario frames made by src/prepare_data.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_split(data_dir: str | Path, split: str) -> np.ndarray:
    """uint8 array (N, H, W, 3)."""
    path = Path(data_dir) / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.prepare_data` (or jobs/prepare_data.sh) first.")
    return np.load(path)


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W,3) -> float (N,3,H,W) in [-1, 1]."""
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


class InfiniteLoader:
    """Random minibatches from a tensor held entirely on the GPU.

    At 64x64 the whole subsampled dataset is only a few hundred MB, so keeping it on the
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
        x = self.data[idx]
        if self.hflip:
            flip = torch.rand(self.bs, generator=self.g).to(x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x
