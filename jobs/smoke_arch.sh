#!/bin/bash
#SBATCH --job-name=smoke_arch
#SBATCH --partition=coe-gpu-class-grn
#SBATCH --qos=coe-gpu-students-grn
#SBATCH --account=cs6966
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# Account/partition/qos above are Louie's defaults. To use your own WITHOUT editing this
# file, put SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in jobs/cluster.env and
# 'source jobs/cluster.env' before sbatch (env vars override #SBATCH lines), or pass
# them on the command line: sbatch --account=X --partition=Y --qos=Z jobs/<job>.sh

# SMOKE TEST for the "arch" experiment: U-Net size (small | med | large)
# Trains one quick, okay-ish model (5k steps) and makes the same plots a full sweep
# would, but for this single model, so you can see what the analysis looks like.
#   sbatch jobs/smoke_arch.sh                  (extra args go to src/train.py)
#   sbatch jobs/smoke_arch.sh --arch <value>    (try another value; its run folder and plots_<value>/ are named after it)
source jobs/env.sh
# Work out which run this job trains (the last --arch / --run_name you passed wins), so the
# plots show only that one model.
RUN=large; prev=""
for x in "$@"; do
    case "$prev" in --arch) RUN=$x ;; --run_name) RUN_NAME=$x ;; esac
    prev=$x
done
RUN=${RUN_NAME:-$RUN}
EXP=smoke_arch
python -m src.train --experiment "$EXP" --run_name "$RUN" --arch large --data_dir /scratch/general/vast/u1332544/tweets-me-a-cfm/data/processed \
    --steps 5000 --sample_every 1000 --ckpt_every 1000 --n_gen 1000 "$@" || exit 1
python -m src.plot --experiment "$EXP" --axis arch --runs "$RUN" --plots_name "plots_$RUN"
echo "Look at outputs/$EXP/plots_$RUN/ (metrics_bars.png, samples_grid.png, loss_curves.png)"
