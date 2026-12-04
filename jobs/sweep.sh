#!/bin/bash
# Submit one training job per variant of ONE experiment axis, then a plotting job that
# runs after all of them finish. Run on a LOGIN node from the repo root (not with sbatch):
#
#   bash jobs/sweep.sh <axis> <variant> [<variant> ...] [-- <extra src/train.py args>]
#
#   bash jobs/sweep.sh arch small med large
#   bash jobs/sweep.sh path linear cosine vp
#   bash jobs/sweep.sh coupling independent ot
#   bash jobs/sweep.sh ema 0 0.99 0.999 0.9999
#   bash jobs/sweep.sh arch small med large -- --steps 40000 --path cosine
#
# Runs go to outputs/<axis>/<variant>/ (override the folder with EXP_NAME=myname).
# All axes you are NOT sweeping keep the src/train.py defaults unless you pass them
# after "--", so keep those extra args identical between experiments you compare.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f jobs/cluster.env ] && source jobs/cluster.env
mkdir -p logs
source jobs/output_dir.sh   # so the paths printed below are right

axis=${1:?usage: bash jobs/sweep.sh <arch|path|coupling|ema> <variant>... [-- extra args]}
shift
case "$axis" in
    arch) flag=--arch ;;
    path) flag=--path ;;
    coupling) flag=--coupling ;;
    ema) flag=--ema_decay ;;
    *) echo "unknown axis '$axis' (arch|path|coupling|ema)"; exit 1 ;;
esac

variants=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do variants+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
[ ${#variants[@]} -gt 0 ] || { echo "list at least one variant"; exit 1; }

exp=${EXP_NAME:-$axis}
ids=()
for v in "${variants[@]}"; do
    id=$(sbatch --parsable --job-name="train_${exp}_${v}" jobs/train_single.sh \
        --experiment "$exp" --run_name "$v" "$flag" "$v" "${extra[@]}")
    echo "submitted $exp/$v -> job $id"
    ids+=("$id")
done

dep=$(IFS=:; echo "${ids[*]}")
pid=$(sbatch --parsable --dependency=afterany:"$dep" jobs/eval_plots.sh --experiment "$exp" --axis "$axis" --runs "${variants[@]}")
echo "plots job $pid will run after all training jobs finish -> outputs/$exp/plots/"
echo "watch with: squeue -u \$USER"
