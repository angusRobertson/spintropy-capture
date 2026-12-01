#!/bin/bash
# Submit one of this directory's job scripts with sbatch, from anywhere --
# including from inside another job.
#
#   bash scripts/submit/slurm/submit.sh -c 8 -t 1:00:00 scripts/submit/slurm/job.sbatch -- .venv/bin/python ...
#   bash scripts/submit/slurm/submit.sh -A <account> -t 2:00:00 scripts/submit/slurm/job.sbatch -- bash scripts/run_test_parity.sh
#   bash scripts/submit/slurm/submit.sh --test-only -c 1 -t 0:05:00 scripts/submit/slurm/job.sbatch -- hostname
#
# Options before the script go to sbatch; everything after it goes to the
# script, exactly as with sbatch itself. Add --test-only before the script to
# have SLURM check the request without queueing it.
#
# What it does that a bare `sbatch` does not:
#
#   1. Inside another job, it starts sbatch without that job's SLURM_*
#      variables. A job submitted from inside another (an editor's tunnel that
#      is itself a job, or the one-off sweep's relay) otherwise inherits the
#      parent's description, and srun inside the new job then fails: the
#      parent's SLURM_MEM_PER_CPU beside the job's own SLURM_MEM_PER_NODE makes
#      srun refuse both as mutually exclusive.
#      THE SCOPE IS ONE COMMAND. Only the environment handed to this one sbatch
#      changes: not this script's own, not the caller's shell, not the parent
#      job, and nothing of any other process or user. Outside a job nothing is
#      withheld. sbatch's own SLURM_* inputs (`man sbatch`, INPUT ENVIRONMENT
#      VARIABLES) are always kept, SLURM_CONF among them, so the cluster's
#      configuration is read as before. The names withheld are printed; their
#      values are not.
#   2. It passes --partition from the host profile (HOST_SLURM_CPU_PARTITION,
#      HOST_SLURM_GPU_PARTITION in scripts/hosts/<profile>.sh) and --account
#      from scripts/host.conf (HOST_SLURM_ACCOUNT), unless the command line
#      names its own, so the job scripts carry no cluster's names and no
#      user's account. A job script says which kind of node it needs on a line
#      `#SPINTROPY-PARTITION: cpu|gpu`.
#      WITH NO ACCOUNT IT REFUSES. No profile carries an account, and sbatch
#      given none bills the user's default one without saying which. So when
#      HOST_SLURM_ACCOUNT is empty and the command line names no account,
#      nothing is submitted.
#   3. It creates the directory of the script's #SBATCH --output, which SLURM
#      does not, and without which the job fails before its first line.
#   4. It submits from the repository root, so relative --output paths and the
#      scripts' `cd "$SLURM_SUBMIT_DIR"` both mean the repository.

set -o pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO" || exit 1
# shellcheck source=../../lib/host_profile.sh
. "$REPO/scripts/lib/host_profile.sh" || exit 1

# Split the command line at the job script: sbatch's options, then the script,
# then the script's own arguments
sbatch_opts=()
script=""
while [ $# -gt 0 ]; do
    case "$1" in
        *.sbatch | *.sh)
            script="$1"
            shift
            break
            ;;
        -h | --help)
            awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
            exit 0
            ;;
        *)
            sbatch_opts+=("$1")
            shift
            ;;
    esac
done
if [ -z "$script" ] || [ ! -f "$script" ]; then
    echo "submit.sh: name a job script (*.sbatch) to submit; try --help" >&2
    exit 1
fi

# The account and partition, unless the command line already names them
has_opt() {
    local want="$1" opt
    for opt in "${sbatch_opts[@]}"; do
        case "$opt" in "$want" | "$want"=* ) return 0 ;; esac
    done
    return 1
}
kind=$(awk -F': *' '/^#SPINTROPY-PARTITION:/ { print $2; exit }' "$script")
partition=""
case "$kind" in
    gpu) partition="${HOST_SLURM_GPU_PARTITION:-}" ;;
    cpu | "") partition="${HOST_SLURM_CPU_PARTITION:-}" ;;
    *) echo "submit.sh: $script asks for partition kind '$kind'; expected cpu or gpu" >&2; exit 1 ;;
esac
# An account written against its option, -A<name>, which has_opt does not see
has_attached_account() {
    local opt
    for opt in "${sbatch_opts[@]}"; do
        case "$opt" in -A?*) return 0 ;; esac
    done
    return 1
}
if ! has_opt -A && ! has_opt --account; then
    if [ -n "${HOST_SLURM_ACCOUNT:-}" ]; then
        sbatch_opts=(--account="$HOST_SLURM_ACCOUNT" "${sbatch_opts[@]}")
    elif ! has_attached_account; then
        # No silent default: sbatch given no account bills the user's default one
        echo "submit.sh: no SLURM account to submit under, so nothing was submitted." >&2
        echo "  Name one in scripts/host.conf (scripts/host.conf.example shows the line):" >&2
        echo "      HOST_SLURM_ACCOUNT=\"\${HOST_SLURM_ACCOUNT:-<account>}\"" >&2
        echo "  or before the job script on this command line: -A <account> or --account=<account>." >&2
        echo "  (host profile: $HOST_PROFILE, $HOST_PROFILE_BASIS; it names no account)" >&2
        exit 1
    fi
fi
if ! has_opt -p && ! has_opt --partition && [ -n "$partition" ]; then
    sbatch_opts=(--partition="$partition" "${sbatch_opts[@]}")
fi

# The log directory, which SLURM will not create
output=$(awk '/^#SBATCH +(--output|-o)[= ]/ { sub(/^#SBATCH +(--output|-o)[= ]+/, ""); print; exit }' "$script")
[ -n "$output" ] && mkdir -p "$(dirname "$output")"

# The leak in point 1 of the header: inside a job, the parent job's SLURM_*
# variables are withheld from sbatch's environment, and sbatch's own inputs are
# not. Nothing is unset here; `env --unset` below applies to sbatch alone.
# sbatch's inputs are the seven SLURM_* names of `man sbatch`, INPUT
# ENVIRONMENT VARIABLES (slurm 23.11.3)
sbatch_inputs='SLURM_CLUSTERS|SLURM_CONF|SLURM_DEBUG_FLAGS|SLURM_EXIT_ERROR|SLURM_HINT|SLURM_STEP_KILLED_MSG_NODE_ID|SLURM_UMASK'
withheld=()
if [ -n "${SLURM_JOB_ID:-}" ]; then
    mapfile -t withheld < <(compgen -v SLURM_ | grep -vxE "$sbatch_inputs")
fi

echo "host profile: $HOST_PROFILE ($HOST_PROFILE_BASIS)"
if [ "${#withheld[@]}" -gt 0 ]; then
    echo "inside job $SLURM_JOB_ID: withholding its ${#withheld[@]} SLURM_* variable(s) from sbatch: ${withheld[*]}"
fi
echo "sbatch ${sbatch_opts[*]} $script $*"
# SLURM copies this shell's soft limits into the job and its steps
# (PropagateResourceLimitsExcept=MEMLOCK,CPU), and the soft thread limit of a
# shell inside an interactive job can be low enough to fail some two dozen
# MATLAB examples at once. Raised to the hard limit here, every job starts
# with it, a MATLAB run by hand in job.sbatch included. What was inherited
# travels with the job, for the report.
if [ -z "${SPINTROPY_NPROC_INHERITED:-}" ]; then
    while read -r _k1 _k2 _soft _rest; do
        if [ "$_k1 $_k2" = "Max processes" ]; then export SPINTROPY_NPROC_INHERITED="$_soft"; break; fi
    done < /proc/self/limits 2>/dev/null
fi
if ! ulimit -Su hard 2>/dev/null; then
    echo "submit.sh: could not raise the thread limit (ulimit -u) to its hard limit; the job" >&2
    echo "  starts at $(ulimit -Su). The runners refuse on their own check; a command run by hand does not." >&2
fi

exec env "${withheld[@]/#/--unset=}" sbatch "${sbatch_opts[@]}" "$script" "$@"
