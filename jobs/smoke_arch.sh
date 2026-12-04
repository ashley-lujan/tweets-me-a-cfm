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

# SMOKE TEST for the "arch" experiment: U-Net size (any name in configs/arch_sizes.yaml)
# Trains one quick, okay-ish model (5k steps) in a NEW folder and plots just that model:
#   <output root>/output/smoke/smoke_arch_<job id>/<value>/      plots in .../smoke_arch_<job id>/plots/
#   sbatch jobs/smoke_arch.sh                          (extra args go to src/train.py)
#   sbatch jobs/smoke_arch.sh --arch <value>              (try another value)
#   sbatch jobs/smoke_arch.sh --output_root /scratch/general/vast/$USER/cfm
# Continue it later with:  bash jobs/resume.sh <job id> -- --steps 10000
source jobs/env.sh "$@"
RUN=$(arg_value --arch large_128 "$@")
RUN=$(arg_value --run_name "$RUN" "$@")
GROUP="$CFM_OUTPUT_ROOT/outputs/smoke/smoke_arch_${SLURM_JOB_ID:-local$(date +%Y%m%d-%H%M%S)}"
python -m src.train --run_dir "$GROUP/$RUN" --run_name "$RUN" --arch large_128 \
    --data_dir  /scratch/general/vast/u0973502/cfm/data/processed_128_box/ \
    --steps 2000 --sample_every 1000 --ckpt_every 200 --n_gen 1000 "$@" || exit 1
python -m src.plot --group_dir "$GROUP" --axis arch
echo "Look at $GROUP/plots/ (metrics_bars.png, samples_grid.png, loss_curves.png)"
