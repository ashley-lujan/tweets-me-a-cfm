"""Tile images into one PNG with a visible gap between them.

Used for progress/step_XXXXXX.png (train.py), samples_5.png (evaluate.py) and
data/processed/preview.png (prepare_data.py). Only needs numpy + Pillow.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def image_grid(imgs: np.ndarray, ncol: int = 8, pad: int = 4, pad_value: int = 255, scale: int = 2) -> np.ndarray:
    """uint8 (N, H, W, 3) -> one uint8 (rows*H', cols*W', 3) image.

    pad:       pixels of border around and between tiles (in the upscaled image)
    pad_value: border brightness, 255 = white, 0 = black
    scale:     nearest-neighbour upscaling of each tile, so 64x64 frames stay crisp and visible
    """
    imgs = np.asarray(imgs)
    if scale > 1:
        imgs = imgs.repeat(scale, axis=1).repeat(scale, axis=2)
    n, h, w, c = imgs.shape
    ncol = max(1, min(ncol, n))
    nrow = -(-n // ncol)  # ceil
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad, c), pad_value, dtype=np.uint8)
    for i, im in enumerate(imgs):
        r, col = divmod(i, ncol)
        y, x = pad + r * (h + pad), pad + col * (w + pad)
        out[y:y + h, x:x + w] = im
    return out


def save_image_grid(imgs: np.ndarray, path: str | Path, **kw) -> None:
    Image.fromarray(image_grid(imgs, **kw)).save(path)
