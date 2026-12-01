# shellcheck shell=bash
# COSMOS -- LUNARC's SLURM cluster at Lund University, and the worked example
# of a SLURM site's profile. For another cluster, copy this file to
# scripts/hosts/<name>.sh, change the names below, and name the profile in
# scripts/host.conf (HOST_PROFILE=<name>).
#
# Sourced by scripts/lib/host_profile.sh. Every value is ${VAR:-...}, so the
# environment and scripts/host.conf still override it.
#
# THE ACCOUNT IS NOT HERE. A SLURM account is a user's, not the cluster's, so
# it is read from scripts/host.conf (HOST_SLURM_ACCOUNT; see
# scripts/host.conf.example) or given on the command line, and
# scripts/submit/slurm/submit.sh refuses to submit without one.
#
# What is true of COSMOS:
#
#   - lu48 nodes are 2 x 24-core AMD EPYC 7413, one thread per core, 256000 MB,
#     with a 7-day limit and a ONE-MINUTE default time. gpua100 nodes add one
#     A100 and are allocated whole.
#   - A job's CPU set is whatever SLURM hands it, never 0..N-1, and there is no
#     user systemd. Examples are therefore contained as srun steps, not
#     systemd scopes.
#   - Lmod/EasyBuild modules. .venv is built on GCC/14.3.0 + SciPy-bundle/2025.07
#     (Python 3.13.5) and wired by a .pth, so .venv/bin/python needs no module
#     at run time. CUDA and CuPy come from a module, loaded for GPU work only.
#   - /home is GPFS with a 100 GB / 409,600-file quota. Each job has a
#     node-local $NAISS_TMP, wiped when the job ends.
#   - MATLAB R2025b and nothing newer. Upstream Spinach requires R2026a, so the
#     harness runs R2025b through scripts/matlab_benchmarks/r2025b_shim/,
#     which answers that one release check and leaves the Spinach tree
#     unedited. MATLAB runs WITHOUT its module -- version, JVM,
#     Parallel Computing Toolbox and licence all checked under `env -i` -- and
#     the module is not loaded, because it would prepend MATLAB's own
#     libraries (libhdf5, libzstd, ...) to LD_LIBRARY_PATH for everything
#     launched after it.

# ---------------------------------------------------------------- identity ---
# One label for the whole cluster. `hostname -s` is a different compute node
# on every job, and a label per node would scatter one sweep's tables.
HOST_LABEL="${HOST_LABEL:-cosmos}"

# ------------------------------------------------------------------ MATLAB ---
MATLAB="${MATLAB:-/sw/pkg/matlab/R2025b/bin/matlab}"

# --------------------------------------------------------- where it writes ---
# Job-transient files go to the job's node-local scratch, which is wiped when
# the job ends, and to tmp/ outside a job. Never to /tmp, which is the node's
# root disk and is shared by every job on the node.
GUARDS_SCRATCH_ROOT="${GUARDS_SCRATCH_ROOT:-${NAISS_TMP:-}}"

# ------------------------------------------------------------------- SLURM ---
# Every run that computes goes through SLURM here. The runners refuse to start
# outside a job (guards_require_scheduler): outside one, this shell is on a
# login node shared by the whole cluster.
HOST_SCHEDULER="${HOST_SCHEDULER:-slurm}"
# The partitions, read by scripts/submit/slurm/submit.sh, which passes one to
# sbatch unless the command line names its own. The account is not set here
# (see the header).
HOST_SLURM_CPU_PARTITION="${HOST_SLURM_CPU_PARTITION:-lu48}"
HOST_SLURM_GPU_PARTITION="${HOST_SLURM_GPU_PARTITION:-gpua100}"

# ----------------------------------------------------------------- modules ---
# The GPU stack, from the cluster's own CuPy module. Built for the same Python
# and SciPy-bundle as .venv.
HOST_GPU_MODULES="${HOST_GPU_MODULES:-GCC/14.3.0 OpenMPI/5.0.8 CuPy/13.6.0-CUDA-12.9.1}"
# A virtual X server, because MATLAB R2025b cannot draw a figure without a
# display: with no DISPLAY its first figure aborts MATLAB ("no Qt platform
# plugin could be initialized", exit 137), and QT_QPA_PLATFORM=offscreen
# turns the abort into a hang. It runs with -auth, with a cookie in job
# scratch, written by this module's own xauth (host_start_xvfb says why).
HOST_XVFB_MODULES="${HOST_XVFB_MODULES:-GCCcore/13.3.0 Xvfb/21.1.14}"

# ------------------------------------------------------- the site's own ---
# A site may keep settings it does not publish in a companion file named after
# this one, with _private before .sh, beside it; it is sourced when it exists.
# This site's holds the settings that only its own tools outside this harness
# read. host_profile.sh sources a profile by its absolute path, so the
# companion's path, built from this file's own, is absolute too.
if [ -f "${BASH_SOURCE[0]%.*}_private.${BASH_SOURCE[0]##*.}" ]; then
    # shellcheck source=/dev/null
    . "${BASH_SOURCE[0]%.*}_private.${BASH_SOURCE[0]##*.}"
fi


# host_env_setup <purpose...>
# `python`: clear a PYTHONPATH inherited from the calling shell. .venv carries
# its module paths in a .pth, and a PYTHONPATH left by some other module would
# be searched BEFORE them, so a stray SciPy-bundle could replace numpy under a
# run without any message saying so.
# `gpu`: load CUDA and CuPy, after a purge so that whatever the calling shell
# had loaded cannot swap a dependency underneath them. Then PYTHONPATH is cut
# back to CuPy's own directory: the module also puts SciPy-bundle and
# Python-bundle-PyPI there, which .venv's .pth already carries, and on
# PYTHONPATH they would come BEFORE the venv and replace every distribution
# the venv takes newer than the modules', in GPU runs only. The directory is
# lib/python3.13/site-packages because 3.13 is the Python of this site's
# modules (HOST_GPU_MODULES); a site whose modules carry another Python
# changes the three paths below.
# `matlab`: MATLAB is run by absolute path, without its module; inside a job,
# or with no DISPLAY outside one, a virtual X server is started for its
# figures (HOST_XVFB_MODULES), with -auth, with a cookie in job scratch, and
# host_env_teardown stops it and removes the cookie.
host_env_setup() {
    local purpose
    for purpose in "$@"; do
        case "$purpose" in
            python)
                if [ -n "${PYTHONPATH:-}" ]; then
                    echo "host_env_setup: clearing PYTHONPATH inherited from the calling shell: $PYTHONPATH" >&2
                    unset PYTHONPATH
                fi
                ;;
            gpu)
                if declare -F module >/dev/null 2>&1; then
                    module purge >/dev/null 2>&1
                fi
                # shellcheck disable=SC2086
                host_module_load $HOST_GPU_MODULES || return 1
                if [ -z "${EBROOTCUPY:-}" ] || [ ! -d "$EBROOTCUPY/lib/python3.13/site-packages" ]; then
                    echo "host_env_setup: CuPy loaded but \$EBROOTCUPY/lib/python3.13/site-packages is missing" >&2
                    return 1
                fi
                export PYTHONPATH="$EBROOTCUPY/lib/python3.13/site-packages"
                ;;
            matlab)
                # Inside a job, always a server of the job's own. A DISPLAY
                # inherited from the submitting shell -- a desktop session,
                # ssh -X -- names a display the compute node cannot reach, and
                # R2025b then aborts at its first figure. Outside a job a
                # DISPLAY that is set is used as it is.
                if [ -n "${SLURM_JOB_ID:-}" ] || [ -z "${DISPLAY:-}" ]; then
                    host_start_xvfb || return 1
                fi
                ;;
            *)
                echo "host_env_setup: unknown purpose '$purpose' (python, matlab or gpu)" >&2
                return 1
                ;;
        esac
    done
    return 0
}


# host_start_xvfb -- start Xvfb on a display number it chooses itself
# (-displayfd), so that two jobs on one node cannot collide, with -auth and a
# cookie, and export DISPLAY and XAUTHORITY. Started from a subshell, so its
# module never enters this shell's environment; MATLAB needs only the DISPLAY
# and the cookie.
#
# Without -auth any user on the node could connect to the server. The cookie
# file is written to the job's scratch inside a job, and to the repository's
# tmp/ outside one, never to /tmp. The server itself writes only the /tmp
# paths compiled into it, which no option moves: its socket
# /tmp/.X11-unix/X<n>, that directory, which outlives the server, and the
# keymap /tmp/server-<n>.xkm, which the server removes once read. Under
# -displayfd a server was seen to write no lock file /tmp/.X<n>-lock, traced
# or untraced. MATLAB's JVM, which is not this server's, writes two more such
# paths: its perf data, /tmp/hsperfdata_<user>, and its attach socket,
# /tmp/.java_pid<pid>, through a transient /tmp/.java_pid<pid>.tmp, which the
# JVM removes at exit.
host_start_xvfb() {
    local xauth_bin cookie fdfile display tries=0

    # The cookie's two tools. xauth is the Xvfb module's own, resolved to its
    # path in a subshell so that the module never enters this shell; the
    # module ships no mcookie, so that one is the node's.
    # shellcheck disable=SC2086
    xauth_bin=$( host_module_load $HOST_XVFB_MODULES >/dev/null 2>&1 && command -v xauth )
    if [ -z "$xauth_bin" ] || ! command -v mcookie >/dev/null 2>&1; then
        echo "host_env_setup: the X server needs a cookie, and xauth (from $HOST_XVFB_MODULES)" \
            "or mcookie is missing" >&2
        return 1
    fi

    # The cookie file, mode 0600 from mktemp, and the cookie, which must be 32
    # hex digits
    HOST_XVFB_AUTH=$(mktemp -p "${GUARDS_SCRATCH_ROOT:-$HOST_PROFILE_REPO/tmp}" xvfb-auth.XXXXXX) || return 1
    cookie=$(mcookie)
    if [[ ! "$cookie" =~ ^[[:xdigit:]]{32}$ ]]; then
        echo "host_env_setup: mcookie did not print a cookie of 32 hex digits (it printed ${#cookie} characters)" >&2
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
        return 1
    fi

    # An entry for :0, written BEFORE the server starts, whatever display it
    # will take: the server reads its -auth file when its first client
    # connects and takes every cookie in it, and a file still empty at that
    # moment admits any local client. The cookie reaches xauth on stdin, from
    # the builtin printf, never on a command line, which /proc shows to every
    # user on the node. xauth can exit 0 without writing the file, so the file
    # is checked as well: here, that it is no longer empty.
    if ! printf 'add %s . %s\n' ":0" "$cookie" | "$xauth_bin" -q -f "$HOST_XVFB_AUTH" source - \
        || [ ! -s "$HOST_XVFB_AUTH" ]; then
        echo "host_env_setup: $xauth_bin could not write the X server's cookie to $HOST_XVFB_AUTH" >&2
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
        return 1
    fi

    # The server, on the first free display, which it reports through fd 3
    fdfile=$(mktemp -p "${GUARDS_SCRATCH_ROOT:-$HOST_PROFILE_REPO/tmp}" xvfb-display.XXXXXX) || {
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
        return 1
    }
    (
        # shellcheck disable=SC2086
        host_module_load $HOST_XVFB_MODULES >/dev/null || exit 1
        exec Xvfb -displayfd 3 -auth "$HOST_XVFB_AUTH" -screen 0 1920x1080x24 -nolisten tcp 3>"$fdfile"
    ) >/dev/null 2>&1 &
    HOST_XVFB_PID=$!
    while [ ! -s "$fdfile" ] && kill -0 "$HOST_XVFB_PID" 2>/dev/null && [ "$tries" -lt 40 ]; do
        sleep 0.5
        tries=$(( tries + 1 ))
    done
    display=$(tr -dc '0-9' < "$fdfile" 2>/dev/null)
    rm -f "$fdfile"
    if [ -z "$display" ]; then
        echo "host_env_setup: Xvfb did not start (modules: $HOST_XVFB_MODULES)" >&2
        kill "$HOST_XVFB_PID" 2>/dev/null
        HOST_XVFB_PID=""
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
        return 1
    fi

    # An entry for the display the server took, on stdin as above: a client
    # looks its cookie up by display number, and -displayfd takes the first
    # free one, so on a node that already runs a server the :0 entry alone
    # admits nobody. A FamilyLocal entry, the form xvfb-run writes, is enough,
    # because MATLAB runs in a step on the same node. The file already holds
    # the :0 entry, so [ -s ] cannot see a failed write here: `list` must print
    # an entry for the display, and it prints nothing, exiting 0, when there is
    # none.
    if ! printf 'add %s . %s\n' ":$display" "$cookie" | "$xauth_bin" -q -f "$HOST_XVFB_AUTH" source - \
        || [ -z "$("$xauth_bin" -q -f "$HOST_XVFB_AUTH" list ":$display")" ]; then
        echo "host_env_setup: $xauth_bin could not add the cookie for display :$display to $HOST_XVFB_AUTH" >&2
        kill "$HOST_XVFB_PID" 2>/dev/null
        HOST_XVFB_PID=""
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
        return 1
    fi

    export DISPLAY=":$display" XAUTHORITY="$HOST_XVFB_AUTH"
    echo "virtual X server for MATLAB's figures: DISPLAY=$DISPLAY (Xvfb pid $HOST_XVFB_PID), cookie in $HOST_XVFB_AUTH"
}


# host_env_teardown -- stop the Xvfb host_env_setup started, if any, and
# remove its cookie file
host_env_teardown() {
    if [ -n "${HOST_XVFB_PID:-}" ]; then
        kill "$HOST_XVFB_PID" 2>/dev/null
        HOST_XVFB_PID=""
    fi
    # The cookie goes once its server has gone
    if [ -n "${HOST_XVFB_AUTH:-}" ]; then
        rm -f -- "$HOST_XVFB_AUTH"
        HOST_XVFB_AUTH=""
    fi
    return 0
}
