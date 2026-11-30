#!/bin/bash
#SBATCH --job-name=smoke_path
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

# SMOKE TEST for the "path" experiment: probability path (linear | cosine | vp)
# Trains one quick, okay-ish model (5k steps) and makes the same plots a full sweep
# would, but for this single model, so you can see what the analysis looks like.
#   sbatch jobs/smoke_path.sh                  (extra args go to src/train.py)
source jobs/env.sh
EXP=smoke_path
python -m src.train --experiment "$EXP" --run_name cosine --path cosine \
    --steps 5000 --sample_every 1000 --ckpt_every 1000 --n_gen 1000 "$@"
python -m src.plot --experiment "$EXP"
echo "Look at outputs/$EXP/plots/ (metrics_bars.png, samples_grid.png, loss_curves.png)"
