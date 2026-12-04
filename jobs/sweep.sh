#!/bin/bash
# Train one NEW model per variant of ONE experiment axis (a single SLURM job array, so all
# models share one job id), then make the plots once they have all finished.
# Run on a LOGIN node from the repo root (not with sbatch):
#
#   bash jobs/sweep.sh <axis> <variant> [<variant> ...] [-- <extra src/train.py args>]
#
#   bash jobs/sweep.sh arch small med large
#   bash jobs/sweep.sh path linear cosine vp -- --arch med
#   bash jobs/sweep.sh coupling independent ot -- --steps 40000
#   bash jobs/sweep.sh ema 0 0.99 0.999 0.9999 -- --output_root /scratch/general/vast/$USER/cfm
#
# Results: <output root>/output/sweep/sweep_<axis>_<job id>/<variant>/, plots in .../plots/
# Every sweep gets a new folder, so nothing from an earlier sweep is reused or overwritten.
# Continue a sweep later (e.g. after a time-out):  bash jobs/resume.sh <job id>
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f jobs/cluster.env ] && source jobs/cluster.env
source jobs/args.sh
mkdir -p logs

axis=${1:?usage: bash jobs/sweep.sh <arch|path|coupling|ema> <variant>... [-- extra args]}
shift
case "$axis" in arch|path|coupling|ema) ;; *) echo "unknown axis '$axis' (arch|path|coupling|ema)"; exit 1 ;; esac

variants=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do variants+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
[ ${#variants[@]} -gt 0 ] || { echo "list at least one variant"; exit 1; }
set_output_root "${extra[@]}"

export CFM_ARRAY_MODE=new CFM_AXIS="$axis" CFM_VARIANTS="${variants[*]}"
aid=$(sbatch --parsable --job-name="sweep_${axis}" --array=0-$((${#variants[@]} - 1)) \
    jobs/train_array.sh "${extra[@]}")
aid=${aid%%;*}
group="$CFM_OUTPUT_ROOT/output/sweep/sweep_${axis}_${aid}"
echo "submitted sweep job $aid: ${#variants[@]} models (${variants[*]}) -> $group/"

pid=$(sbatch --parsable --dependency=afterany:"$aid" jobs/eval_plots.sh \
    --group_dir "$group" --axis "$axis" --runs "${variants[@]}")
echo "plots job ${pid%%;*} runs after all of them -> $group/plots/"
echo "watch:  squeue -u \$USER        resume later:  bash jobs/resume.sh $aid"
