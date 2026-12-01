# shellcheck shell=bash
# Which machine this is, and what running here needs.
#
# Sourced by scripts/lib/runner_guards.sh and by the submit front-end,
# scripts/submit/slurm/submit.sh. Sourcing it twice is harmless.
#
# WHY PROFILES. This folder moves between machines, and a cluster with a
# scheduler and modules needs other things than a box with neither. What a
# machine needs -- its modules, its MATLAB, its scheduler's partitions, where a
# job's scratch goes -- is a property of the HOST TYPE, and it travels with the
# folder as scripts/hosts/<profile>.sh. scripts/hosts/cosmos.sh, a SLURM
# cluster, is the worked example. What is particular to one DEVICE, or to one
# user of it (the scheduler's account), stays in scripts/host.conf, which is
# git-ignored.
#
# THE PRECEDENCE, highest first:
#
#     environment variable  >  scripts/host.conf  >  scripts/hosts/<profile>.sh  >  derived default
#
# Every assignment in host.conf and in a profile is written VAR="${VAR:-value}",
# which is what makes that order hold: a one-off `MATLAB=/other/matlab bash ...`
# still beats both files.
#
# THE TWO CONFIGURATIONS. HPC is a SLURM cluster: scripts/hosts/cosmos.sh,
# detected below, or a copy of it named in host.conf for another cluster.
# Workstation is one box with no scheduler: scripts/hosts/workstation.sh,
# never detected, chosen in host.conf with HOST_PROFILE=workstation.
#
# THE PROFILE is named by HOST_PROFILE, in the environment or in host.conf.
# Otherwise it is DETECTED, and every banner says which:
#
#   cosmos    the SLURM cluster's ClusterName is "cosmos"
#   none      anything else -- every value derived from the machine
#
# A site may keep what it does not publish -- detectors of its own, say -- in a
# companion file named after this one, with _private before .sh, beside it; it
# is sourced when it exists. A detector there is a function
# host_profile_detect_private, which prints a profile name or nothing, and
# which host_profile_detect asks once the detectors above have matched nothing.
#
# Sets HOST_PROFILE, HOST_PROFILE_BASIS, HOST_PROFILE_FILE and
# GUARDS_HOST_CONF_LOADED. Defines host_env_setup, host_env_teardown and
# host_module_load.

HOST_PROFILE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# scripts/host.conf first, so that it can both name the profile and override
# anything the profile sets.
GUARDS_HOST_CONF="${GUARDS_HOST_CONF:-$HOST_PROFILE_REPO/scripts/host.conf}"
if [ -f "$GUARDS_HOST_CONF" ]; then
    # shellcheck source=/dev/null
    . "$GUARDS_HOST_CONF"
    GUARDS_HOST_CONF_LOADED=1
else
    GUARDS_HOST_CONF_LOADED=0
fi

# The site's companion file, where it has one: this file's own path with
# _private before its extension. Every caller sources this file by an absolute
# path, so the companion's is absolute too.
if [ -f "${BASH_SOURCE[0]%.*}_private.${BASH_SOURCE[0]##*.}" ]; then
    # shellcheck source=/dev/null
    . "${BASH_SOURCE[0]%.*}_private.${BASH_SOURCE[0]##*.}"
fi


# host_profile_detect -> stdout: a profile name, or nothing
# The cluster name is read from the SLURM configuration file before asking the
# controller, because reading a file cannot hang on a busy slurmctld. The
# site's own detectors (host_profile_detect_private) are asked last.
host_profile_detect() {
    local cluster=""
    if [ -n "${SLURM_CONF:-}" ] && [ -r "$SLURM_CONF" ]; then
        cluster=$(awk -F= 'tolower($1) == "clustername" { gsub(/[ \t]/, "", $2); print $2; exit }' "$SLURM_CONF")
    fi
    if [ -z "$cluster" ] && command -v scontrol >/dev/null 2>&1; then
        cluster=$(timeout 20 scontrol show config 2>/dev/null | awk '$1 == "ClusterName" { print $3; exit }')
    fi
    case "$cluster" in
        cosmos) echo cosmos; return 0 ;;
    esac
    if declare -F host_profile_detect_private >/dev/null 2>&1; then
        host_profile_detect_private
    fi
    return 0
}


# host_env_setup <purpose...>
# Make this shell ready to run one kind of work: `python`, `matlab` or `gpu`.
# The default does nothing, which is right for a box that needs nothing
# loaded; a profile that needs modules overrides it. Called by each runner for
# its OWN purpose only, so that one language's environment -- MATLAB's
# libraries, CUDA's -- never leaks into the other's runs.
host_env_setup() {
    return 0
}

# host_env_teardown
# Undo whatever host_env_setup started -- a virtual X server, say. Called from
# each runner's EXIT trap. The default has nothing to undo.
host_env_teardown() {
    return 0
}


# host_module_load <module...>
# Load Lmod modules, initialising Lmod first in a shell that has not. A module
# that does not load is an ERROR: a run on the wrong interpreter or the wrong
# BLAS would report on the wrong thing, and say nothing about it.
host_module_load() {
    if ! declare -F module >/dev/null 2>&1 && [ -r /etc/profile.d/modules.sh ]; then
        # shellcheck source=/dev/null
        . /etc/profile.d/modules.sh
    fi
    if ! declare -F module >/dev/null 2>&1; then
        echo "host_module_load: this shell has no 'module' command (Lmod not initialised)" >&2
        return 1
    fi
    module load "$@" || { echo "host_module_load: 'module load $*' failed" >&2; return 1; }
    local name
    for name in "$@"; do
        if ! module is-loaded "$name"; then
            echo "host_module_load: $name is not loaded after 'module load'" >&2
            return 1
        fi
    done
    return 0
}


if [ -n "${HOST_PROFILE:-}" ]; then
    HOST_PROFILE_BASIS="set by HOST_PROFILE"
else
    HOST_PROFILE="$(host_profile_detect)"
    HOST_PROFILE_BASIS="detected"
    if [ -z "$HOST_PROFILE" ]; then
        HOST_PROFILE=none
        HOST_PROFILE_BASIS="no profile matched this machine"
    fi
fi

HOST_PROFILE_FILE=""
if [ "$HOST_PROFILE" != "none" ]; then
    HOST_PROFILE_FILE="$HOST_PROFILE_REPO/scripts/hosts/$HOST_PROFILE.sh"
    if [ ! -f "$HOST_PROFILE_FILE" ]; then
        echo "HOST_PROFILE=$HOST_PROFILE names no profile: $HOST_PROFILE_FILE does not exist." >&2
        echo "  the profiles are: $(cd "$HOST_PROFILE_REPO/scripts/hosts" && ls -- *.sh | sed 's/\.sh$//' | tr '\n' ' ')" >&2
        # shellcheck disable=SC2317
        return 1 2>/dev/null || exit 1
    fi
    # shellcheck source=/dev/null
    . "$HOST_PROFILE_FILE"
fi
