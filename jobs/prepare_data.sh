#!/bin/bash
#SBATCH --job-name=download_data
#SBATCH --partition=coe-gpu-class-grn
#SBATCH --qos=coe-gpu-students-grn
#SBATCH --account=cs6966
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Account/partition/qos above are Louie's defaults. To use your own WITHOUT editing this
# file, put SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in jobs/cluster.env and
# 'source jobs/cluster.env' before sbatch (env vars override #SBATCH lines), or pass
# them on the command line: sbatch --account=X --partition=Y --qos=Z jobs/<job>.sh

# Download FeiyanZhou/mario_data (first time only; cached in data/raw/), keep every 10th frame,
# resize, block train/test split -> data/processed_<size>_<filter>/
# Extra args go to src/prepare_data.py, e.g.
#   sbatch jobs/prepare_data.sh                                  # 64px, box filter
#   sbatch jobs/prepare_data.sh --image_size 128                 # 128px, reuses the cached download
#   sbatch jobs/prepare_data.sh --image_size 128 --resize_filter nearest
# If a run is killed, the output folder still holds everything up to the last checkpoint
# (every --save_every frames). Resubmit the same command to continue the download, or add
# --cached_only to rebuild from what was already downloaded without downloading more.
source jobs/env.sh
python -m src.prepare_data "$@"
