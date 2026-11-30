#!/bin/bash
# One-time setup, run on a CHPC LOGIN node from the repo root:   bash jobs/setup_env.sh
# Creates a conda env (default name "cfm") with everything in requirements.txt.
set -euo pipefail
[ -f jobs/cluster.env ] && source jobs/cluster.env
CFM_CONDA_MODULE=${CFM_CONDA_MODULE:-miniforge3}
CFM_CONDA_ENV=${CFM_CONDA_ENV:-cfm}

module load "$CFM_CONDA_MODULE" || { echo "module $CFM_CONDA_MODULE not found; try 'module spider miniforge'"; exit 1; }
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^$CFM_CONDA_ENV\s" || conda create -y -n "$CFM_CONDA_ENV" python=3.11
conda activate "$CFM_CONDA_ENV"
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
mkdir -p logs
echo "Done. Jobs will activate '$CFM_CONDA_ENV' automatically via jobs/env.sh."
