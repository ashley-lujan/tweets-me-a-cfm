# Sourced by env.sh and sweep.sh: pick the output root and link ./outputs to it.
if [ -z "${CFM_OUTPUT_DIR:-}" ]; then
    if [ -d /scratch/general/vast ]; then
        CFM_OUTPUT_DIR=/scratch/general/vast/$USER/tweets-me-a-cfm/outputs
    else
        CFM_OUTPUT_DIR=$PWD/outputs   # not on CHPC: keep outputs in the repo
    fi
fi
export CFM_OUTPUT_DIR
mkdir -p "$CFM_OUTPUT_DIR"
# Link ./outputs -> $CFM_OUTPUT_DIR (never clobber a real ./outputs folder).
if [ "$CFM_OUTPUT_DIR" != "$PWD/outputs" ]; then
    if [ -L outputs ] || [ ! -e outputs ]; then
        ln -sfn "$CFM_OUTPUT_DIR" outputs
    else
        echo "warning: ./outputs is a real folder; results are in $CFM_OUTPUT_DIR" >&2
    fi
fi
