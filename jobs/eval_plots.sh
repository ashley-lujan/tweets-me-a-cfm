#!/bin/bash
#SBATCH --job-name=eval_plots
#SBATCH --partition=coe-gpu-class-grn
#SBATCH --qos=coe-gpu-students-grn
#SBATCH --account=cs6966
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Account/partition/qos above are Louie's defaults. To use your own WITHOUT editing this
# file, put SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in jobs/cluster.env and
# 'source jobs/cluster.env' before sbatch (env vars override #SBATCH lines), or pass
# them on the command line: sbatch --account=X --partition=Y --qos=Z jobs/<job>.sh

# Bar charts (train vs test metrics), 5-image grid per model, loss curves, metric table
# for every model in one smoke/sweep job. Figures land in <job folder>/plots/.
#   sbatch jobs/eval_plots.sh --job_id 1234
#   sbatch jobs/eval_plots.sh --group_dir output/sweep/sweep_arch_1234 --runs small med large
#   sbatch jobs/eval_plots.sh --job_id 1234 --output_root /scratch/general/vast/$USER/cfm
source jobs/env.sh "$@"
python -m src.plot "$@"
