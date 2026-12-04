#!/bin/bash
# Continue training the models of an earlier smoke or sweep job, IN ITS OWN FOLDER, then
# re-make its plots. Run on a LOGIN node from the repo root (not with sbatch):
#
#   bash jobs/resume.sh <job id> [<model> ...] [-- <extra src/train.py args>]
#
#   bash jobs/resume.sh 1234                       # every model in output/*/*_1234/
#   bash jobs/resume.sh 1234 large                 # only the "large" model
#   bash jobs/resume.sh 1234 -- --steps 40000      # train further than originally planned
#   bash jobs/resume.sh 1234 -- --output_root /scratch/general/vast/$USER/cfm   # if it lives there
#
# Each model reloads its saved settings and checkpoint; only --steps and logging/eval flags can
# change. A model already at its target steps is just re-evaluated.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f jobs/cluster.env ] && source jobs/cluster.env
source jobs/args.sh
mkdir -p logs

jid=${1:?usage: bash jobs/resume.sh <job id> [model ...] [-- extra args]}
shift
models=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do models+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
set_output_root "${extra[@]}"

shopt -s nullglob
hits=("$CFM_OUTPUT_ROOT"/output/*/*_"$jid")
[ ${#hits[@]} -eq 1 ] || { echo "expected one folder output/*/*_$jid under $CFM_OUTPUT_ROOT, found ${#hits[@]}: ${hits[*]:-none}"; exit 1; }
group=${hits[0]}

if [ ${#models[@]} -eq 0 ]; then
    for d in "$group"/*/; do [ -f "$d/ckpt.pt" ] && models+=("$(basename "$d")"); done
fi
for m in "${models[@]}"; do
    [ -f "$group/$m/ckpt.pt" ] || { echo "no checkpoint at $group/$m/ckpt.pt"; exit 1; }
done
[ ${#models[@]} -gt 0 ] || { echo "no models with a checkpoint in $group"; exit 1; }

export CFM_ARRAY_MODE=resume CFM_GROUP_DIR="$group" CFM_VARIANTS="${models[*]}"
aid=$(sbatch --parsable --job-name="resume_${jid}" --array=0-$((${#models[@]} - 1)) \
    jobs/train_array.sh "${extra[@]}")
aid=${aid%%;*}
echo "resume job $aid: ${models[*]} in $group/"
pid=$(sbatch --parsable --dependency=afterany:"$aid" jobs/eval_plots.sh --group_dir "$group")
echo "plots job ${pid%%;*} re-makes $group/plots/ afterwards"
