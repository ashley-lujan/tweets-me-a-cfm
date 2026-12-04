# Sourced by every job script: go to the repo root and activate the Python environment.
# Customise via jobs/cluster.env (copy jobs/cluster.env.example).
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
[ -f jobs/cluster.env ] && source jobs/cluster.env

CFM_CONDA_MODULE=${CFM_CONDA_MODULE:-miniforge3}
CFM_CONDA_ENV=${CFM_CONDA_ENV:-cfm}
if [ -f .venv/bin/activate ] && [ -z "${CFM_USE_CONDA:-}" ]; then
    source .venv/bin/activate
else
    module load "$CFM_CONDA_MODULE" 2>/dev/null || true
    eval "$(conda shell.bash hook)"
    conda activate "$CFM_CONDA_ENV"
fi

# Keep the Hugging Face download cache out of your (small) home directory.
export HF_HOME=${HF_HOME:-$PWD/data/hf_cache}
export PYTHONUNBUFFERED=1
mkdir -p logs

# Where models, metrics and plots go: <output root>/output/...  The output root is
# --output_root DIR if the job was given one, else $CFM_OUTPUT_ROOT (jobs/cluster.env), else the repo.
# Call as `source jobs/env.sh "$@"` so it can see --output_root.
source jobs/args.sh
set_output_root "$@"
echo "== output root: $CFM_OUTPUT_ROOT/output"

echo "== $(date) | job ${SLURM_JOB_ID:-local} on $(hostname) | python: $(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
