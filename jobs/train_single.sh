#!/bin/bash
#SBATCH --job-name=train_single
#SBATCH --partition=coe-gpu-class-grn
#SBATCH --qos=coe-gpu-students-grn
#SBATCH --account=cs6966
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Account/partition/qos above are Louie's defaults. To use your own WITHOUT editing this
# file, put SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in jobs/cluster.env and
# 'source jobs/cluster.env' before sbatch (env vars override #SBATCH lines), or pass
# them on the command line: sbatch --account=X --partition=Y --qos=Z jobs/<job>.sh

# Train ONE model. Every argument is passed to src/train.py, e.g.
#   sbatch jobs/train_single.sh --experiment arch --run_name large --arch large
# Re-submitting the same command resumes from outputs/<experiment>/<run_name>/ckpt.pt.
source jobs/env.sh
python -m src.train "$@"
