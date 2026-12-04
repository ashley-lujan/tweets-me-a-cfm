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

# Train ONE model in a new folder: <output root>/output/single/single_<job id>/<run_name>/
#   sbatch jobs/train_single.sh --arch large --path cosine
#   sbatch jobs/train_single.sh --arch large --output_root /scratch/general/vast/$USER/cfm
# Continue an existing model instead (same folder, saved settings):
#   sbatch jobs/train_single.sh --resume_dir output/sweep/sweep_arch_1234/large --steps 40000
# (jobs/resume.sh does this for a whole smoke/sweep job from its job id.)
source jobs/env.sh "$@"
python -m src.train "$@"
