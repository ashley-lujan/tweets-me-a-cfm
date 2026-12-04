#!/bin/bash
#SBATCH --job-name=smoke_coupling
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

# SMOKE TEST for the "coupling" experiment: noise/data pairing (independent | ot)
# Trains one quick, okay-ish model (5k steps) in a NEW folder and plots just that model:
#   <output root>/output/smoke/smoke_coupling_<job id>/<value>/      plots in .../smoke_coupling_<job id>/plots/
#   sbatch jobs/smoke_coupling.sh                          (extra args go to src/train.py)
#   sbatch jobs/smoke_coupling.sh --coupling <value>              (try another value)
#   sbatch jobs/smoke_coupling.sh --output_root /scratch/general/vast/$USER/cfm
# Continue it later with:  bash jobs/resume.sh <job id> -- --steps 10000
source jobs/env.sh "$@"
RUN=$(arg_value --coupling ot "$@")
RUN=$(arg_value --run_name "$RUN" "$@")
GROUP="$CFM_OUTPUT_ROOT/output/smoke/smoke_coupling_${SLURM_JOB_ID:-local$(date +%Y%m%d-%H%M%S)}"
python -m src.train --run_dir "$GROUP/$RUN" --run_name "$RUN" --coupling ot \
    --steps 5000 --sample_every 1000 --ckpt_every 1000 --n_gen 1000 "$@" || exit 1
python -m src.plot --group_dir "$GROUP" --axis coupling
echo "Look at $GROUP/plots/ (metrics_bars.png, samples_grid.png, loss_curves.png)"
