# Data: Mario gameplay frames

**Source:** [FeiyanZhou/mario_data](https://huggingface.co/datasets/FeiyanZhou/mario_data) on Hugging Face.
The rows are consecutive frames from Mario gameplay recordings, so neighbouring rows are almost
identical images.

Nothing big is committed here. `src/prepare_data.py` (or `sbatch jobs/prepare_data.sh`) builds
each version of the data into its own git-ignored folder named after its size and resize filter:

```bash
sbatch jobs/prepare_data.sh                                    # -> data/processed_64_box/   (the default)
sbatch jobs/prepare_data.sh --image_size 128                   # -> data/processed_128_box/
sbatch jobs/prepare_data.sh --image_size 128 --resize_filter nearest   # -> data/processed_128_nearest/
```

Training uses `data/processed_64_box` unless you pass `--data_dir`, e.g.
`bash jobs/sweep.sh arch small_128 med_128 -- --data_dir data/processed_128_box`.
The model is built for whatever image size that folder holds (see "Image size and the model" below).

**Hugging Face is only downloaded once.** The first run saves the kept frames (every 10th) at their
original resolution in `data/raw/frames_.../`, as small files of 500 frames (`shard_00000.npz`, ...)
written while it downloads. A `done.json` file appears when the whole dataset is in. Every later run
with a different `--image_size`, `--resize_filter` or split settings reuses that cache and needs no
network (the log says "reading complete cache"). A different `--every` or `--order_column` makes a new
cache folder. `--refresh_raw` deletes it and downloads again. The cache is roughly 0.2 MB per frame (a
few GB for tens of thousands of frames). Delete `data/raw/` whenever you like; it is rebuilt on the next run.

### If the job dies part-way (out of memory, time limit, scancel)

Nothing is lost and nothing has to be re-downloaded:

* **The output folder is already usable.** Every `--save_every` kept frames (default 2000) the job
  rewrites `train.npy`, `test.npy`, `splits.csv`, `summary.json` and `preview.png` with all the frames
  so far. Each file is written to a temporary name and then renamed, so a kill never leaves a
  half-written file. `summary.json` has `"complete": false` and `last_original_index` until the full
  dataset is done.
* **Rerun the same command to continue.** It reads the cached shards (log: "reading PARTIAL cache"),
  then resumes after the last cached frame. Hugging Face streaming still has to read past the
  earlier rows to get there, but it doesn't decode or keep them.
* **Or stop downloading:** `--cached_only` builds the folder from exactly what is cached and never
  touches the network. Good when you decide the frames you have are enough.

Memory stays small: the job keeps at most 500 full-size frames, plus every frame at the final size
(about 0.3 GB for 25k frames at 64px, 1.2 GB at 128px).
(Data built before this change sits in `data/processed/`: 64px, bicubic. It still works with `--data_dir data/processed`.)

## What the preprocessing does

1. **Stream the dataset in its original row order.** The image column is detected automatically
   (the first column of type `Image`). If the column has another name, pass `--image_column NAME`.
   If the rows need sorting first (for example by a frame-index column), pass `--order_column NAME`.
   The detected schema is saved to `summary.json`, so check it after the first run.
2. **Keep every 10th frame** (`--every 10`). This drops most of the near-duplicate frames.
   `original_index` in `splits.csv` records which raw row each kept frame came from.
3. **Resize to N×N RGB** (`--image_size`, default 64) with `--resize_filter` (default `box`).
   Frames are squashed to a square, not cropped, so the whole screen is kept.
   * `box` averages each block of source pixels evenly, and `nearest` keeps exact pixel colours, so both keep
     the hard edges of pixel art. `bicubic`, `lanczos` and `bilinear` smooth them; bicubic was the old
     default and made frames visibly soft, which also caps how sharp any model's samples can be.
   * 64 keeps training affordable on one GPU; 128 shows much more detail (240 → 120 rows is an exact
     halving of the original ~256×240 frame) at about 4× the compute per step; 32 is for very fast tests.
   * See [Pillow's resampling filters](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#filters).
4. **Split train/test by contiguous blocks** (`--split_mode block`, the default):
   * The kept frames are cut into blocks of 50 kept frames (`--block_size 50`, which is 500 raw
     frames of gameplay).
   * Each block is **test** with probability 10% (`--test_frac 0.1`), decided by `--seed 0` and the
     block's position. The rest are **train**. So the test set is *about* 10%, and adding more frames
     never moves an earlier frame between train and test: a partial dataset from a killed job has the
     same split as the start of the full one. (Before this change the split picked exactly 10% of blocks,
     so folders built with the old code have a different split. Rebuild them to compare runs fairly.)
   * Why blocks? Even 10 frames apart, frame *k* and frame *k+1* show nearly the same screen. A
     random per-frame split would put near-copies of test images into the training set, and the
     test metrics would quietly measure memorisation. Keeping whole stretches of gameplay together
     makes the test set much closer to truly unseen scenes. `--split_mode random` exists so you
     can compare the two.
5. **No horizontal flip augmentation by default.** Mario scrolls left to right, so flipped
   frames are not realistic. `--hflip` turns it on in `src/train.py` if you want to try it.

## Files produced in `data/processed_<size>_<filter>/`

| File | Contents |
|---|---|
| `train.npy` | `uint8` array `(N_train, size, size, 3)` |
| `test.npy` | `uint8` array `(N_test, size, size, 3)` |
| `splits.csv` | `kept_index, original_index, block, split`, one row per kept frame |
| `summary.json` | settings, counts (`n_kept`, `n_train`, `n_test`), `complete` (false while the job is still running or after a kill), original frame size, detected schema |
| `preview.png` | 16 evenly spaced kept frames, to sanity-check what the model will see |

Everyone who runs `prepare_data` with the same arguments and seed gets the same split, so you and
your partner can each build it locally. The split depends only on the frames and the split settings,
not on the size or filter, so the 64px and 128px versions use the same train/test frames.
Re-running with the same settings overwrites that one folder.

## Image size and the model

No code changes are needed: training reads the image size from `--data_dir` and builds the U-Net for it.
What changes is the *shape* of a given size name (see [configs/README.md](../configs/README.md)):

* Each `ch_mult` entry halves the image once. `med` (`[1, 2, 2, 2]`) goes 64 → 32 → 16 → 8 on 64px data
  but 128 → 64 → 32 → 16 on 128px data, so its deepest level sees less of the screen at a time. The
  `*_128` sizes in `configs/arch_sizes.yaml` add one level so they have the same shape on 128px data.
  `python -m src.unet --list --image_size 128` shows every size's levels and parameter count.
* `attn_res` is in pixels of the feature map, so `[16]` means "the 16×16 level" at any image size, and a
  value the network never reaches is skipped with a warning.
* The image size must halve cleanly once per extra level (e.g. 64 or 128 with up to 5 levels); otherwise
  the model stops with a clear message.
* Only compare FID/KID between runs on the same image size. The plot titles show each job's data size and filter.
* 128px uses about 4× the memory per image: big sizes may need `--batch_size 64`.

## Offline testing

`python -m src.prepare_data --source fake --n_fake 2000` writes synthetic "side-scroller" frames
with the same file layout (into `data/processed_<size>_<filter>_fake/`). It is only for checking the code runs without Hugging Face access.
