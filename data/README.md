# Data: Mario gameplay frames

**Source:** [FeiyanZhou/mario_data](https://huggingface.co/datasets/FeiyanZhou/mario_data) on Hugging Face.
The rows are consecutive frames from Mario gameplay recordings, so neighbouring rows are almost
identical images.

Nothing big is committed here. `src/prepare_data.py` (or `sbatch jobs/prepare_data.sh`) builds
everything into `data/processed/`, which is git-ignored.

## What the preprocessing does

1. **Stream the dataset in its original row order.** The image column is detected automatically
   (the first column of type `Image`). If the column has another name, pass `--image_column NAME`.
   If the rows need sorting first (for example by a frame-index column), pass `--order_column NAME`.
   The detected schema is saved to `summary.json`, so check it after the first run.
2. **Keep every 10th frame** (`--every 10`). This drops most of the near-duplicate frames.
   `original_index` in `splits.csv` records which raw row each kept frame came from.
3. **Resize to 64x64 RGB** (`--image_size 64`) with bicubic resampling. Frames are squashed, not
   cropped, so the whole screen is kept. 64x64 keeps training affordable on one GPU. Use 32 for
   very fast experiments, or 128 if you have the GPU hours.
4. **Split train/test by contiguous blocks** (`--split_mode block`, the default):
   * The kept frames are cut into blocks of 50 kept frames (`--block_size 50`, which is 500 raw
     frames of gameplay).
   * 10% of blocks (`--test_frac 0.1`) are picked at random (`--seed 0`) to be **test**. The rest are **train**.
   * Why blocks? Even 10 frames apart, frame *k* and frame *k+1* show nearly the same screen. A
     random per-frame split would put near-copies of test images into the training set, and the
     test metrics would quietly measure memorisation. Keeping whole stretches of gameplay together
     makes the test set much closer to truly unseen scenes. `--split_mode random` exists so you
     can compare the two.
5. **No horizontal flip augmentation by default.** Mario scrolls left to right, so flipped
   frames are not realistic. `--hflip` turns it on in `src/train.py` if you want to try it.

## Files produced in `data/processed/`

| File | Contents |
|---|---|
| `train.npy` | `uint8` array `(N_train, 64, 64, 3)` |
| `test.npy` | `uint8` array `(N_test, 64, 64, 3)` |
| `splits.csv` | `kept_index, original_index, block, split`, one row per kept frame |
| `summary.json` | settings, counts (`n_kept`, `n_train`, `n_test`), original frame size, detected schema |
| `preview.png` | 16 evenly spaced kept frames, to sanity-check what the model will see |

Everyone who runs `prepare_data` with the same arguments and seed gets the same split, so you and
your partner can each build it locally. Re-running overwrites `data/processed/`.

## Offline testing

`python -m src.prepare_data --source fake --n_fake 2000` writes synthetic "side-scroller" frames
with the same file layout. It is only for checking the code runs without Hugging Face access.
