#!/bin/bash
#SBATCH --job-name=train_array
#SBATCH --partition=coe-gpu-class-grn
#SBATCH --qos=coe-gpu-students-grn
#SBATCH --account=cs6966
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Account/partition/qos above are Louie's defaults. To use your own WITHOUT editing this
# file, put SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in jobs/cluster.env and
# 'source jobs/cluster.env' before sbatch (env vars override #SBATCH lines), or pass
# them on the command line: sbatch --account=X --partition=Y --qos=Z jobs/<job>.sh

# One task of a SLURM job array: trains (or resumes) ONE model of a sweep / resume.
# Don't submit this by hand: jobs/sweep.sh and jobs/resume.sh do, setting these variables:
#   CFM_ARRAY_MODE  new | resume
#   CFM_VARIANTS    space-separated model names; task i handles the i-th one
#   CFM_AXIS        (new)    arch | path | coupling | ema
#   CFM_GROUP_DIR   (resume) the job folder holding the models
# Arguments are passed on to src/train.py.
source jobs/env.sh "$@"
read -r -a VARIANTS <<< "$CFM_VARIANTS"
v=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
echo "== array task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID -> model '$v' ($CFM_ARRAY_MODE)"

if [ "$CFM_ARRAY_MODE" = "resume" ]; then
    python -m src.train --resume_dir "$CFM_GROUP_DIR/$v" "$@"
else
    case "$CFM_AXIS" in
        arch) flag=--arch ;; path) flag=--path ;; coupling) flag=--coupling ;; ema) flag=--ema_decay ;;
    esac
    GROUP="$CFM_OUTPUT_ROOT/output/sweep/sweep_${CFM_AXIS}_${SLURM_ARRAY_JOB_ID}"
    python -m src.train --run_dir "$GROUP/$v" --run_name "$v" "$@" "$flag" "$v"
fi
