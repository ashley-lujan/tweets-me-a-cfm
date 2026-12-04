# Architecture sizes

The U-Net that predicts the velocity `v_theta(x_t, t)` is built from a **named size** in a YAML file.
The default file is [`arch_sizes.yaml`](arch_sizes.yaml). It ships with the original three sizes:

| name | params (64x64) | base_ch | ch_mult | num_res_blocks | attn_res | dropout |
|---|---|---|---|---|---|---|
| `small` | 1.1M | 32 | [1, 2, 2] | 1 | [16] | 0.0 |
| `med` | 9.0M | 64 | [1, 2, 2, 2] | 2 | [16] | 0.1 |
| `large` | 37M | 128 | [1, 2, 2, 2] | 2 | [16, 8] | 0.1 |

Check the names and parameter counts at any time, without a GPU:

```bash
python -m src.unet --list
python -m src.unet --list --arch_config configs/my_sizes.yaml
```

## The file format

```yaml
# Each name under `sizes` can be passed as --arch <name>.
# A field a size leaves out falls back to `defaults`.
defaults:
  base_ch: 64
  ch_mult: [1, 2, 2, 2]
  num_res_blocks: 2
  attn_res: [16]
  num_heads: 4
  dropout: 0.1

sizes:
  tiny:
    base_ch: 32
    ch_mult: [1, 2]
    num_res_blocks: 1
    attn_res: []
    dropout: 0.0
  a:              # same as defaults except a bit wider (~20M params)
    base_ch: 96
  xl:             # ~260M params: an illustration, far too big for a 4-hour job
    base_ch: 192
    ch_mult: [1, 2, 3, 4]
    num_res_blocks: 3
    attn_res: [16, 8]
```

* Size names can be any string (`tiny`, `xl`, `a`, `w128_d3`, ...).
* A misspelled field or an unknown `--arch` name stops the job right away with a message that lists
  the valid options.
* Sizes appear on the plots in the order they are listed in the file, unless you pass `--runs` to the plotting step.
* You can add sizes to `arch_sizes.yaml`, or keep your own file (e.g. `configs/ali_sizes.yaml`) and
  pass `--arch_config configs/ali_sizes.yaml`. Your partner's runs are not affected.

## What the fields mean: width and depth

Flow matching itself does not set the model size. Size is a property of the network that predicts
the velocity, here a U-Net. Its size settings fall into two groups, width and depth, plus attention.

**Width** is how many channels (feature maps) each layer has.

* `base_ch`: channels at the top level, at full image resolution.
* `ch_mult`: how many times `base_ch` each level gets. `[1, 2, 2, 2]` with `base_ch: 64` gives
  64, 128, 128, 128 channels.

**Depth** is how many layers the image passes through.

* The **length** of `ch_mult` is the number of resolution levels. Each extra entry halves the image
  once more (64 → 32 → 16 → 8 pixels), so deeper levels see more of the screen at once.
* `num_res_blocks`: residual blocks at each level, on both the way down and the way up.

**Attention and other settings**

* `attn_res`: the resolutions (in pixels) that get a self-attention layer. Attention lets distant
  parts of the frame interact (e.g. the ground on the left and a pipe on the right). Its memory cost
  grows with (pixels)², so it is normally used only at 16x16 and smaller. `[]` means no attention,
  except the one in the middle (bottleneck) of the network, which is always there.
* `num_heads`: attention heads. Every level's channel count (`base_ch * ch_mult[i]`) must be divisible
  by it.
* `dropout`: dropout inside the residual blocks. Helps bigger models on a small dataset.

**Rule of thumb for parameters:** doubling the width gives about 4x the parameters, because every
convolution grows with in-channels × out-channels. Doubling `num_res_blocks` gives about 1.5x
(less than 2x, because the decoder always has one extra block per level and the middle of the network is fixed).
That is why `small` → `med` → `large` goes 1.1M → 9M → 37M.

## How to make a model wider or deeper

**Wider:** raise `base_ch`, or raise the numbers inside `ch_mult`.

```yaml
sizes:
  w64:             { base_ch: 64,  ch_mult: [1, 2, 2, 2] }   # channels 64, 128, 128, 128     (9.0M)
  w128:            { base_ch: 128, ch_mult: [1, 2, 2, 2] }   # 2x wider: 128, 256, 256, 256   (36M, ~4x)
  w64_wide_bottom: { base_ch: 64,  ch_mult: [1, 2, 4, 4] }   # wider only at low resolutions  (25M)
```

**Deeper:** raise `num_res_blocks` (more blocks at each resolution), or add an entry to `ch_mult`
(one more downsampling level).

```yaml
sizes:
  d1: { base_ch: 64, ch_mult: [1, 2, 2],    num_res_blocks: 1 }  # 3 levels: 64 -> 32 -> 16 px   (4.4M)
  d2: { base_ch: 64, ch_mult: [1, 2, 2],    num_res_blocks: 2 }  # same levels, 2x the blocks     (6.5M)
  d3: { base_ch: 64, ch_mult: [1, 2, 2, 2], num_res_blocks: 2 }  # adds an 8x8 level too          (9.0M)
```

Parameter counts in brackets assume 64x64 images and the `defaults` from the format example above. `{ ... }` is just YAML's one-line form of the indented style; both work.

**For a clean experiment, change one thing at a time.** If sizes differ only in `base_ch`, any change
in FID can be put down to width. If they differ only in `num_res_blocks`, it can be put down to depth.
Run `python -m src.unet --list` to check the parameter counts before spending GPU hours. For a fair
width-vs-depth comparison you could also pick a wide model and a deep model with *similar* parameter
counts.

Limits: the image size must be divisible by 2 once per extra `ch_mult` entry (64 or 128 with up to
5 entries is fine); otherwise the model stops with a clear message. In practice use 3–5 entries.
Every value in `attn_res` should be a resolution the network actually reaches (64, 32, 16, 8, ...
on 64px data); otherwise it is skipped with a warning.

## Image size

The model is built for the image size of the data you train on (`--data_dir`), so the same size name
has a different shape on 64px and 128px data: each `ch_mult` entry halves the image, and `attn_res` is
in pixels. The YAML includes `small_128`, `med_128`, `large_128`: one extra level so that on 128x128
data they have the same shape (same deepest resolution) as `small`, `med`, `large` on 64x64.

```bash
python -m src.unet --list --image_size 128      # parameter counts and levels at 128px
bash jobs/sweep.sh arch small_128 med_128 large_128 -- --data_dir data/processed_128_box --batch_size 64
```

## Using sizes in every experiment

`--arch` is an ordinary training flag, so you can fix it to any size while sweeping a different axis.

| Axis | Flag | Values |
|---|---|---|
| Architecture size | `--arch <name>` (+ optional `--arch_config <file>`) | any name in the YAML |
| Probability path | `--path` | `linear`, `cosine`, `vp` |
| Data pairing | `--coupling` | `independent` (same as `uniform`), `ot` |
| EMA rate | `--ema_decay` | any number, `0` = off, e.g. `0.999` |

```bash
# one model with every axis set
sbatch jobs/train_single.sh --run_name try1 \
    --arch xl --path cosine --coupling ot --ema_decay 0.9999

# compare sizes, with the other axes fixed
bash jobs/sweep.sh arch tiny small a xl -- --path cosine --coupling ot --ema_decay 0.999

# compare paths, all on size "a"
bash jobs/sweep.sh path linear cosine vp -- --arch a

# compare pairings on xl with the cosine path
bash jobs/sweep.sh coupling independent ot -- --arch xl --path cosine

# compare EMA rates on tiny, from your teammate's size file
bash jobs/sweep.sh ema 0 0.99 0.999 0.9999 -- --arch tiny --arch_config configs/ali_sizes.yaml

# same sweep on two sizes: each sweep gets its own output/sweep/sweep_path_<job id>/ folder
bash jobs/sweep.sh path linear cosine vp -- --arch tiny
bash jobs/sweep.sh path linear cosine vp -- --arch xl --output_root /scratch/general/vast/$USER/cfm
```

Each run's `config.json` and `model_final.pt` store the size name **and** the full settings it used
(`arch_params`). Old runs therefore still load correctly after the YAML is edited.

## Further reading

* Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). The U-Net design used here (Appendix B).
* Dhariwal, Nichol. *Diffusion Models Beat GANs on Image Synthesis.* 2021. [arXiv:2105.05233](https://arxiv.org/abs/2105.05233). Section 3 tests width, depth, heads and attention resolutions one at a time, close to what this experiment does.
* Karras et al. *Analyzing and Improving the Training Dynamics of Diffusion Models* (EDM2). 2024. [arXiv:2312.02696](https://arxiv.org/abs/2312.02696). Its sizes XS–XXL scale only the width, a useful contrast.
* Peebles, Xie. *Scalable Diffusion Models with Transformers* (DiT). 2023. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). How quality scales with model compute (Gflops), for transformers instead of U-Nets.
