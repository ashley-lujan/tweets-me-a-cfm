# Small helpers shared by the job scripts (sourced, not run).

# arg_value FLAG DEFAULT "$@"  -> prints the value after the LAST occurrence of FLAG, else DEFAULT
arg_value() {
    local flag=$1 val=$2 prev=""; shift 2
    for x in "$@"; do [ "$prev" = "$flag" ] && val=$x; prev=$x; done
    printf '%s\n' "$val"
}

# set_output_root "$@"  -> exports CFM_OUTPUT_ROOT as an absolute path:
#   --output_root DIR on the command line  >  $CFM_OUTPUT_ROOT (e.g. from jobs/cluster.env)  >  the repo folder
set_output_root() {
    local root
    root=$(arg_value --output_root "${CFM_OUTPUT_ROOT:-$PWD}" "$@")
    mkdir -p "$root/output"
    CFM_OUTPUT_ROOT=$(cd "$root" && pwd)
    export CFM_OUTPUT_ROOT
}
