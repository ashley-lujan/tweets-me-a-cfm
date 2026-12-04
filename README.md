# tweets-me-a-cfm: flow matching on Mario frames

Starter code for training **flow matching** image generators on Mario gameplay frames
([FeiyanZhou/mario_data](https://huggingface.co/datasets/FeiyanZhou/mario_data)) on the University
of Utah CHPC cluster, and for comparing four design choices:

| Experiment axis | Flag in `src/train.py` | Variants |
|---|---|---|
| Architecture size | `--arch <name>` (+ `--arch_config <yaml>`) | any size name in [`configs/arch_sizes.yaml`](configs/arch_sizes.yaml); ships with `small` (1.1M params), `med` (9M), `large` (37M) |
| Probability (velocity) path | `--path` | `linear` (rectified flow / CondOT), `cosine` (trig. VP), `vp` (DDPM-style VP) |
| Data pairing (coupling) | `--coupling` | `independent` (a.k.a. `uniform`), `ot` (minibatch optimal transport) |
| EMA of weights | `--ema_decay` | any float, `0` = off (e.g. `0 0.99 0.999 0.9999`) |

Architecture sizes are named entries in a YAML file, so you can add your own (`tiny`, `xl`, `a`, ...)
and use them in any experiment. **[configs/README.md](configs/README.md) explains the size fields, how to
make a model wider or deeper, and has examples.**

Defaults when an axis is not being varied: `--arch small --path linear --coupling independent --ema_decay 0.999`,
20k steps, batch 128, lr 2e-4, 64x64 images.

## Repository layout

```
configs/   arch_sizes.yaml: the named U-Net sizes; README.md: how width/depth map to its fields
data/      README.md explains the every-10th-frame subsampling and the block train/test split
           processed/ (git-ignored) is where train.npy / test.npy / splits.csv are written
src/
  prepare_data.py   download, keep every 10th frame, resize, split
  unet.py           U-Net velocity model built from a named size; `python -m src.unet` lists sizes
  flow.py           probability paths, couplings (independent / OT), EMA, CFM loss, ODE sampler
  train.py          train ONE model (all four axes are CLI flags); resumable
  evaluate.py       final metrics (loss, FID, KID on train and test) + 5 sample images
  plot.py           compare all runs of an experiment: bar charts, image grid, loss curves
jobs/
  setup_env.sh      one-time conda env setup (login node)
  cluster.env.example   your account/partition/qos; copy to jobs/cluster.env
  prepare_data.sh   SLURM: build the dataset
  train_single.sh   SLURM: train one model (args go straight to src/train.py)
  smoke_{arch,path,coupling,ema}.sh   SLURM: one quick model + its plots, per experiment
  sweep.sh          login node: submit one train job per variant + a plots job after them
  eval_plots.sh     SLURM: make the plots for an experiment
outputs/   (git-ignored symlink to your CHPC scratch) outputs/<experiment>/<variant>/ saved models, logs, metrics;
           plots in outputs/<experiment>/plots/
logs/      SLURM stdout/stderr, named <job-name>-<jobid>.out
```

## How flow matching works here (short version)

We learn a velocity field `v_theta(x, t)` that moves Gaussian noise (`t = 0`) to Mario frames (`t = 1`).
For a noise sample `x0` and a data frame `x1`, a **probability path** defines a point
`x_t = alpha(t) x1 + sigma(t) x0` and its velocity `u_t = alpha'(t) x1 + sigma'(t) x0`.
Training regresses `v_theta(x_t, t)` onto `u_t` (the conditional flow matching loss). To generate,
we start from noise and integrate `dx/dt = v_theta(x, t)` from 0 to 1 with a midpoint ODE solver
(`--sample_steps 50`). See `src/flow.py`, which is short and commented.

* **Paths** change *which* curve connects noise and data. `linear` is a straight line, which gives
  constant-speed targets. `cosine` and `vp` keep variance roughly constant along the path, as in diffusion models.
* **Coupling** changes *which* noise sample is paired with which image. `independent` pairs at random.
  `ot` solves a small optimal transport problem inside each minibatch, so every image is paired with
  nearby noise. This gives straighter, less-crossing paths, which usually helps with few ODE steps.
* **EMA** keeps an exponential moving average of the weights and evaluates that copy. It smooths out
  SGD noise. The right decay depends on run length: 0.9999 averages over ~10k steps, so it needs long runs.
  We use a warm-up so that short runs are not dominated by the random initialisation.

## Setup on CHPC (once per person)

```bash
git clone https://github.com/ashley-lujan/tweets-me-a-cfm.git && cd tweets-me-a-cfm
cp jobs/cluster.env.example jobs/cluster.env   # edit account / partition / qos if yours differ
source jobs/cluster.env
bash jobs/setup_env.sh                         # creates conda env "cfm" from requirements.txt
sbatch jobs/prepare_data.sh                    # builds data/processed/  (check logs/download_data-*.out)
```

Always submit jobs **from the repo root**; the scripts use paths relative to it.

### Entering the conda environment in your own terminal

You don't need this to submit jobs, because every job activates the environment itself (`jobs/env.sh`).
You do need it to run Python by hand, e.g. `python -m src.unet --list`. In conda, "entering" an
environment means activating it. It stays active in that terminal until you leave it or log out.

```bash
module load miniforge3              # makes the `conda` command available
eval "$(conda shell.bash hook)"     # lets `conda activate` work in this shell
conda activate cfm                  # enter the env: your prompt now starts with (cfm)
which python                        # should point inside the cfm env
conda deactivate                    # leave it again
```

* Without the `eval` line, `conda activate` often fails with "your shell has not been properly
  configured". Running `conda init bash` once saves that setup in your `~/.bashrc`, and after that
  `module load miniforge3` plus `conda activate cfm` is enough.
* If `module load miniforge3` fails, run `module spider miniforge` to find the exact name on CHPC.
* If you picked another env name (`CFM_CONDA_ENV` in `jobs/cluster.env`), use it instead of `cfm`.

The commands above put you on a **login node** (no GPU, light work only). To try things on a GPU
interactively, request an interactive session first, then activate the env on the node you get:

```bash
salloc --account=cs6966 --partition=coe-gpu-class-grn --qos=coe-gpu-students-grn \
       --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=01:00:00
module load miniforge3 && eval "$(conda shell.bash hook)" && conda activate cfm
nvidia-smi                          # check the GPU is visible
```

More: [CHPC Python/conda guide](https://www.chpc.utah.edu/documentation/software/python-anaconda.php),
[conda: managing environments](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html).

### Where trained models are saved

Every run saves its models to **scratch**, not your home directory:
`/scratch/general/vast/$USER/tweets-me-a-cfm/outputs/<experiment>/<variant>/`.
The jobs also create a symlink `./outputs` in the repo that points there, so `outputs/arch/small/` works
from the repo root. To use another location, set `CFM_OUTPUT_DIR` in `jobs/cluster.env`.

Each run folder contains:

| File | What it is |
|---|---|
| `ckpt.pt` | full checkpoint (weights, EMA weights, optimiser, step), saved every `--ckpt_every` steps; used to resume |
| `model_final.pt` | just the final weights used for sampling (EMA if enabled) plus the config; the file to keep |
| `config.json`, `log.csv` | all settings, and the loss curve |
| `metrics.json`, `samples_5.png`, `progress/` | final metrics, the 5 images, sample grids during training |

CHPC's scratch is large but **purged when files go unused for about 60 days**
([CHPC storage docs](https://www.chpc.utah.edu/resources/storage_services.php)). Copy the
`model_final.pt` files and `plots/` folders you need for the report to your home or group space.

To load a saved model yourself:

```python
import torch
from src.train import build_model_from_cfg
ck = torch.load("outputs/arch/small/model_final.pt", map_location="cpu")
model = build_model_from_cfg(ck["cfg"]); model.load_state_dict(ck["state_dict"])
```

**Different account or partition?** The `#SBATCH` lines carry Louie's defaults
(`coe-gpu-class-grn`, `coe-gpu-students-grn`, `cs6966`). You don't need to edit them: sbatch lets the
`SBATCH_ACCOUNT`, `SBATCH_PARTITION` and `SBATCH_QOS` environment variables override the script, so
`source jobs/cluster.env` once per login shell (sweep.sh does it for you). You can also pass flags
directly: `sbatch --account=X --partition=Y --qos=Z jobs/train_single.sh ...`. Run `myallocation` on
CHPC to see which accounts and partitions you have.

After `prepare_data` finishes, open `data/processed/preview.png` and `summary.json` to check the frames
look right and the train/test counts make sense. If it fails to find the image column, rerun with
`--image_column <name>` (the log prints the dataset's columns).

## The four experiments

Every experiment follows the same three steps:

1. **Smoke test** (one quick model, ~5k steps) to check the pipeline and see what the analysis looks like.
   Pass a different value to try it (e.g. `sbatch jobs/smoke_path.sh --path vp`); each value gets its
   own run folder and `plots_<value>/`, and only that one model is plotted.
2. **Sweep**: train one full model per variant.
3. **Plots**: bar charts of final metrics on train and test, plus 5 generated images per model.
   `sweep.sh` submits this step automatically after the training jobs. You can also rerun it any time.

Results land in `outputs/<experiment>/plots/` (smoke tests: `outputs/smoke_<axis>/plots_<value>/`).
Every figure is titled from the runs' saved settings: what is being compared, each model's value
(with parameter count for sizes), and the settings held fixed (other axes, steps, FID sample count).

* `metrics_bars.png`: one panel per metric (flow matching loss, FID, KID), with a train bar and a test bar for each model
* `samples_grid.png`: one row per model, 5 images each, from the same noise seeds so rows are comparable
* `loss_curves.png`: training loss and test-set loss over steps
* `metrics_table.md` / `.csv`: the numbers behind the chart

### 1. Architecture size

Sizes come from `configs/arch_sizes.yaml` (see [configs/README.md](configs/README.md)). List the names
in the sweep in the order you want them on the plots.

```bash
python -m src.unet --list                       # every size + its parameter count (no GPU needed)
sbatch jobs/smoke_arch.sh                       # one small model -> outputs/smoke_arch/plots_small/
sbatch jobs/smoke_arch.sh --arch tiny --arch_config configs/my_sizes.yaml   # -> outputs/smoke_arch/plots_tiny/
bash jobs/sweep.sh arch small med large         # -> outputs/arch/{small,med,large}, plots in outputs/arch/plots/

# your own sizes: add them to the YAML, or keep them in a separate file
bash jobs/sweep.sh arch tiny small xl -- --arch_config configs/my_sizes.yaml
```

`large` is about 30x the parameters of `small` and much slower per step. If it hits the 4-hour limit,
resubmit the same command and it resumes from its checkpoint:
`sbatch jobs/train_single.sh --experiment arch --run_name large --arch large`, then
`sbatch jobs/eval_plots.sh --experiment arch`.

### 2. Probability path

```bash
sbatch jobs/smoke_path.sh                       # one cosine-path model
bash jobs/sweep.sh path linear cosine vp
```

Note that the flow matching **loss is not comparable across paths**, because each path has a different
regression target. Compare paths with FID/KID and the image grid. Also try fewer sampling steps
(`python -m src.evaluate --run_dir outputs/path/linear --sample_steps 10`): straighter paths should degrade less.

### 3. Data pairing (coupling)

```bash
sbatch jobs/smoke_coupling.sh                   # one OT-coupled model
bash jobs/sweep.sh coupling independent ot
```

OT coupling adds a Hungarian-algorithm solve per batch on the CPU (cheap at batch 128). Its loss is
also lower *by construction*, because the pairs are easier, so again compare with FID/KID.

### 4. EMA decay

```bash
sbatch jobs/smoke_ema.sh                        # one model with decay 0.999
bash jobs/sweep.sh ema 0 0.99 0.999 0.9999
```

`0` means no EMA (the raw weights are evaluated). Keep the step count identical across variants, and
remember that a decay's effective window (~1/(1-decay) steps) should be well below the run length.

### Holding the other axes fixed, and other knobs

Anything after `--` in `sweep.sh` goes to every training job, so you can fix the other axes or change
the budget, e.g. compare paths on a medium model with OT coupling:

```bash
bash jobs/sweep.sh path linear cosine vp -- --arch med --coupling ot --steps 40000
EXP_NAME=path_med bash jobs/sweep.sh path linear cosine vp -- --arch med   # separate results folder
bash jobs/sweep.sh coupling independent ot -- --arch large --path cosine
bash jobs/sweep.sh ema 0 0.99 0.999 0.9999 -- --arch tiny --arch_config configs/my_sizes.yaml
bash jobs/sweep.sh arch small med large -- --path cosine --coupling ot --ema_decay 0.999
```

Any size name from the YAML works with `--arch` in every experiment, not only the architecture one.
Each run's `config.json` stores the size name *and* its full settings (`arch_params`), so a run stays
reproducible and loadable even if someone edits the YAML later.

Use the same extra arguments for every model you want to compare. Run `python -m src.train --help`
for all options (learning rate, batch size, `--sigma_min`, sampling steps, `--n_gen`, ...).

Train one model by hand:

```bash
sbatch jobs/train_single.sh --experiment mytest --run_name try1 --arch med --path cosine --coupling ot --ema_decay 0.9999
sbatch jobs/eval_plots.sh --experiment mytest
```

## Metrics

Computed by `src/evaluate.py` at the end of training, for both the **train** and the **test** split:

* **Flow matching loss** on real images, with fixed noise and times. A big train-test gap means
  over-fitting. Only comparable between runs that share a path and coupling.
* **FID** (Frechet Inception Distance) between 2000 generated images and real images. Lower is better.
  FID is biased by sample count, so only compare runs evaluated with the same `--n_gen`.
* **KID** (Kernel Inception Distance). Same idea, but unbiased, so it is more reliable with few samples.

FID/KID against the train split asks "does it look like what it trained on?". Against the test split it
asks "does it look like unseen gameplay?". A model that memorises frames looks much better on train
than test. The Inception weights download from GitHub the first time (about 90 MB). If a compute node
has no internet, run any evaluation once on a login node, or pass `--no_fid`.

To re-evaluate with more samples: `python -m src.evaluate --run_dir outputs/arch/med --n_gen 5000`
(inside a GPU job), then rerun `jobs/eval_plots.sh`.

## Local testing without a GPU or Hugging Face

```bash
pip install -r requirements.txt
python -m src.prepare_data --source fake --n_fake 600 --image_size 32 --out_dir /tmp/fake
python -m src.train --data_dir /tmp/fake --experiment t --steps 200 --batch_size 32 --n_gen 64 --sample_steps 10
python -m src.plot --experiment t
```

## Learning resources

Flow matching
* Lipman, Chen, Ben-Hamu, Nickel, Le. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747). The CFM loss, the CondOT (`linear`) and VP (`vp`) paths used here.
* Lipman et al. *Flow Matching Guide and Code.* 2024. [arXiv:2412.06264](https://arxiv.org/abs/2412.06264), code at [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching). The best single reference; Section 4 covers paths and schedulers.
* Liu, Gong, Liu. *Flow Straight and Fast: Rectified Flow.* ICLR 2023. [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
* Albergo, Vanden-Eijnden. *Building Normalizing Flows with Stochastic Interpolants.* ICLR 2023. [arXiv:2209.15571](https://arxiv.org/abs/2209.15571). The trigonometric (`cosine`) interpolant.
* MIT 6.S184 *Introduction to Flow Matching and Diffusion Models* (Holderrieth, Erives), lecture notes and labs: [diffusion.csail.mit.edu](https://diffusion.csail.mit.edu/).

Couplings / optimal transport
* Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024. [arXiv:2302.00482](https://arxiv.org/abs/2302.00482). Code: [TorchCFM](https://github.com/atong01/conditional-flow-matching), whose OT-CFM our `--coupling ot` mirrors.
* Pooladian et al. *Multisample Flow Matching: Straightening Flows with Minibatch Couplings.* ICML 2023. [arXiv:2304.14772](https://arxiv.org/abs/2304.14772).

EMA
* Karras et al. *Analyzing and Improving the Training Dynamics of Diffusion Models* (EDM2). CVPR 2024. [arXiv:2312.02696](https://arxiv.org/abs/2312.02696). Section 3 shows how much EMA length matters and introduces post-hoc EMA.

Architecture and metrics
* Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). The U-Net design we use.
* Heusel et al. *GANs Trained by a Two Time-Scale Update Rule...* (FID). 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500).
* Bińkowski et al. *Demystifying MMD GANs* (KID). 2018. [arXiv:1801.01401](https://arxiv.org/abs/1801.01401).

Cluster
* CHPC Slurm guide: [chpc.utah.edu/documentation/software/slurm.php](https://www.chpc.utah.edu/documentation/software/slurm.php)
* `sbatch` manual, including the `SBATCH_*` input environment variables: [slurm.schedmd.com/sbatch.html](https://slurm.schedmd.com/sbatch.html)
