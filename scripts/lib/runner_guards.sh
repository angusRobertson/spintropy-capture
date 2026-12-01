# shellcheck shell=bash
# The guards ONE example runs under, and the corpus lists a run is built from.
#
# Sourced by scripts/submit/slurm/oneoff.sbatch, which runs one side of one
# example as one job, by scripts/run_test_parity.sh, and by
# scripts/oneoff_sweep.py for its tier and hold-out selections. The MATLAB side
# and the Python side of an example go through the same functions, so that
# both run under the same limits and are measured the same way. Anything that
# differs between the two harnesses shows up later as a false difference
# between the two programs, so the default is to share.
#
# WHAT IS HERE
#   guards_exec, guards_collect, guards_status
#       run ONE example under a memory ceiling and a timeout, read what it
#       used, and name its verdict
#   guards_oom_is_capped, guards_job_holds_node
#       whether an OOM kill was at the example's own memory ceiling
#   guards_cpu_list, guards_first_cpus, guards_ncores
#       the CPUs this process owns
#   guards_raise_nproc
#       raise the thread limit a job inherited
#   guards_require_scheduler
#       refuse to compute outside a job on a host that has a scheduler
#   guards_roster_py, guards_roster_m, guards_infeasible_keys, guards_select_tier
#       the corpus lists: the roster, the hold-out list and the runtime tiers
#   guards_matlab_bin
#       this host's MATLAB binary
#
# THE BACKENDS -- what holds ONE example in guards_exec. GUARDS_BACKEND=srun
# selects the first; otherwise GUARDS_USE_SCOPE=1 selects the second, and the
# third is the default. Nothing here probes for them: a caller sets them after
# sourcing this file, as oneoff.sbatch sets GUARDS_BACKEND=srun.
#
#   srun    inside a SLURM job: each example is a job step, so SLURM gives it a
#           cgroup of its own with a RAM ceiling and a CPU set, and
#           scope_exec.sh reads that cgroup's exact peak and CPU time.
#           run_capped.py runs INSIDE the step, scanning only the step's pids.
#   scope   a systemd user scope with a kernel MemoryMax, for a box with no
#           scheduler.
#   plain   neither: run_capped.py's sampled ceiling and a taskset pin, inside
#           whatever bounds the whole job.
#
# The CPUs are read from the process's OWN CPU set, never taken as 0..N-1: a
# scheduler hands a job CPUs like 29-32, and a count taken from the whole node
# would pin a run to CPUs it does not own.

GUARDS_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARDS_ROOT="$(cd "$GUARDS_LIB_DIR/../.." && pwd)"
GUARDS_RUN_CAPPED="$GUARDS_ROOT/scripts/run_capped.py"
GUARDS_SCOPE_EXEC="$GUARDS_ROOT/scripts/scope_exec.sh"
GUARDS_PYTHON="$GUARDS_ROOT/.venv/bin/python"


# ---------------------------------------------------------- host config ---
#
# THE MACHINE DESCRIPTION comes from scripts/lib/host_profile.sh, which sources
# scripts/host.conf (per device, git-ignored) and then the host's profile,
# scripts/hosts/<profile>.sh (per host type, tracked). It is sourced HERE
# rather than in each caller, so that every script that sources this file reads
# the same description of the machine.
#
# Both files are sourced BEFORE the default below, and every setting in them
# is written `VAR="${VAR:-value}"`, which is what makes the precedence
#
#     environment variable  >  scripts/host.conf  >  host profile  >  derived default
#
# hold in that order. A one-off `MATLAB=/path/to/matlab bash scripts/...`
# therefore still wins over both files.
# shellcheck source=host_profile.sh
. "$GUARDS_LIB_DIR/host_profile.sh" || return 1 2>/dev/null || exit 1

# HOST_LABEL -- this host's name: from the environment, scripts/host.conf or
# the host's profile, or else the machine's short hostname.
HOST_LABEL="${HOST_LABEL:-$(hostname -s 2>/dev/null || echo unknown)}"


# ------------------------------------------------------ the process's share ---

# guards_cpu_list -> the CPUs this process may run on, expanded: "29 30 31 32"
# Read from the kernel's affinity list, so it is right inside a SLURM job, an
# HTCondor slot, a taskset, or nothing at all.
guards_cpu_list() {
    local spec
    spec=$(awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status 2>/dev/null)
    if [ -z "$spec" ]; then
        seq 0 $(( $(nproc 2>/dev/null || echo 1) - 1 )) | tr '\n' ' '
        return 0
    fi
    echo "$spec" | tr ',' '\n' \
        | awk -F- '{ if (NF == 2) { for (c = $1; c <= $2; c++) printf "%d ", c } else printf "%d ", $1 }'
}

# guards_first_cpus <n> -> the first n allowed CPUs as a taskset list: "29-31"
guards_first_cpus() {
    guards_cpu_list | tr ' ' '\n' | sed '/^$/d' | head -n "$1" \
        | awk 'NR == 1 { s = $1; p = $1; next }
               $1 == p + 1 { p = $1; next }
               { printf "%s%s,", s, (p > s ? "-" p : ""); s = $1; p = $1 }
               END { if (NR) printf "%s%s\n", s, (p > s ? "-" p : "") }'
}

# guards_ncores -> the number of cores this process may use. NCORES, set in the
# environment or in scripts/host.conf, overrides the count: it is how a run is
# held to a slice of a machine.
#
# Otherwise the cores are the SMALLER of the CPU mask's size (guards_cpu_list)
# and nproc. The mask is the job's share under SLURM and taskset. GNU nproc
# prints OMP_NUM_THREADS, capped by OMP_THREAD_LIMIT, whenever that is set, and
# the mask's size only otherwise, so alone it could size a run above the CPUs
# it owns. The minimum keeps every reading that is right -- the mask where
# nothing is set, a smaller OpenMP count where one is, and an HTCondor slot's,
# whose OMP_NUM_THREADS is the cores provisioned to it -- and removes only the
# over-size. The OpenMP variables are not unset for the reading: in an HTCondor
# slot with no CPU affinity the mask is the whole node, and those variables
# are the slot's size.
guards_ncores() {
    if [ -n "${NCORES:-}" ]; then echo "$NCORES"; return 0; fi
    local mask_cpus mask_count nproc_count
    read -r -a mask_cpus <<< "$(guards_cpu_list)"
    mask_count=${#mask_cpus[@]}
    nproc_count=$(nproc 2>/dev/null)
    # Either count alone when the other cannot be read, and 8 when neither can
    if [ "$mask_count" -eq 0 ]; then
        echo "${nproc_count:-8}"
    elif [ -z "$nproc_count" ] || [ "$mask_count" -lt "$nproc_count" ]; then
        echo "$mask_count"
    else
        echo "$nproc_count"
    fi
}

# guards_raise_nproc -- raise THIS shell's soft RLIMIT_NPROC to its hard limit.
# Must be called directly, never inside $(...), or only a subshell is raised.
# Sets GUARDS_NPROC_WAS (the soft limit before) and GUARDS_NPROC_LIMIT (after).
#
# WHY. RLIMIT_NPROC (`ulimit -u`) caps the THREADS one user runs on a node --
# every thread of every process, across all of that user's jobs there -- and
# the kernel checks it against the soft limit of whichever process is forking.
# A job can inherit a low one from the shell that submitted it: COSMOS has
# PropagateResourceLimitsExcept=MEMLOCK,CPU, so SLURM copies the soft limit
# into the job and every srun copies it into its step. MATLAB is heavily
# threaded, so some two dozen examples at once can overrun a low inherited
# limit: MATLAB R2025b then dies at startup ("mwboost::thread_resource_error:
# Resource temporarily unavailable") or the harness cannot fork, and each such
# example is recorded FAIL as though it were broken. Any process may raise its
# own soft limit as far as the hard one, and its children inherit the raised
# value.
guards_raise_nproc() {
    local hard soft
    soft=$(ulimit -Su)
    hard=$(ulimit -Hu)
    # For the report only: what the job inherited, if an entry script recorded
    # it before raising the limit first thing (SPINTROPY_NPROC_INHERITED). The
    # raise itself goes by this shell's own soft limit.
    GUARDS_NPROC_WAS="${SPINTROPY_NPROC_INHERITED:-$soft}"
    if [ "$soft" != "$hard" ] && ! ulimit -Su "$hard" 2>/dev/null; then
        echo "REFUSING TO START: could not raise the thread limit (ulimit -u) from $soft to its hard limit $hard." >&2
        return 1
    fi
    GUARDS_NPROC_LIMIT=$(ulimit -Su)
    return 0
}

# guards_require_scheduler -- refuse to run examples from outside a job on a
# host whose profile says its compute goes through a scheduler
# (HOST_SCHEDULER). On COSMOS a shell outside a job is a login node, shared by
# every user of the cluster, and a run sized for a compute node would be
# started on it.
guards_require_scheduler() {
    case "${HOST_SCHEDULER:-none}" in
        none)
            return 0
            ;;
        slurm)
            # Inside a job, and one of the PROJECT's: every job script under
            # scripts/submit/slurm/ exports SPINTROPY_JOB_SCRIPT. Being inside
            # any job is not enough: an editor's tunnel is a job too, and its
            # CPUs and memory are the session's own. An allocation made by hand
            # for this purpose can say so: SPINTROPY_JOB_SCRIPT=interactive.
            if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SPINTROPY_JOB_SCRIPT:-}" ]; then
                return 0
            fi
            if [ -n "${SLURM_JOB_ID:-}" ]; then
                echo "REFUSING TO START: job $SLURM_JOB_ID (${SLURM_JOB_NAME:-?}) is not one of this project's job" >&2
                echo "  scripts, which export SPINTROPY_JOB_SCRIPT; the VS Code tunnel is a job too, and its CPUs" >&2
                echo "  and memory are the session's own. In an allocation made for this run, say so with" >&2
                echo "  SPINTROPY_JOB_SCRIPT=interactive." >&2
            else
                echo "REFUSING TO START: on $HOST_LABEL every run that computes goes through SLURM" >&2
                echo "  (HOST_SCHEDULER=slurm, scripts/hosts/${HOST_PROFILE:-?}.sh), and this shell is not inside a job." >&2
            fi
            echo "  Submit it:  bash scripts/submit/slurm/submit.sh [sbatch options] <job script> [its arguments]" >&2
            return 1
            ;;
        *)
            echo "REFUSING TO START: HOST_SCHEDULER=$HOST_SCHEDULER is not one of none|slurm." >&2
            return 1
            ;;
    esac
}

# guards_job_holds_node -> 0 when this SLURM job holds every CPU of the node
# this runs on; 1 when it does not, or when there is no job. The job's CPUs
# there are the first count of SLURM_JOB_CPUS_PER_NODE ("48", or "48(x2)" for
# two nodes of 48 each), and the node's are `nproc --all`, which, unlike plain
# nproc, reads neither the CPU mask nor the OpenMP variables (guards_ncores).
guards_job_holds_node() {
    local job_spec="${SLURM_JOB_CPUS_PER_NODE:-}" job_cpus node_cpus
    job_cpus="${job_spec%%[!0-9]*}"
    [ -n "$job_cpus" ] || return 1
    node_cpus=$(nproc --all 2>/dev/null)
    [ -n "$node_cpus" ] && [ "$job_cpus" -ge "$node_cpus" ]
}

# guards_oom_is_capped <stats_file> -> 0 when the stats file scope_exec.sh wrote
# records an OOM kill at the example's own memory ceiling; 1 otherwise, and 1
# when there is no stats file. A kill (field 4, oom_kills, above 0) is the
# ceiling when the job reached a memory limit of its own while the example ran
# (field 5, a count, above 0), or when the job holds its whole node
# (guards_job_holds_node), where no other job is there to have used the
# memory. That second arm is the fallback for a node that runs out before the
# job's own limit can fire. A node-wide kill in a job that shares its node is
# not the example's ceiling, and srun's status stands.
guards_oom_is_capped() {
    local oom_kills job_events
    [ -s "$1" ] || return 1
    read -r _ _ _ oom_kills job_events _ < "$1"
    [[ "$oom_kills" =~ ^[0-9]+$ ]] && [ "$oom_kills" -gt 0 ] || return 1
    if [[ "$job_events" =~ ^[0-9]+$ ]] && [ "$job_events" -gt 0 ]; then
        return 0
    fi
    guards_job_holds_node
}

# GUARDS_RUN_CAPPED_EXTRA -- further options for run_capped.py, which the srun
# backend passes after its own and before the command (guards_exec). A bash
# array, which the environment cannot carry: a caller sets it after sourcing
# this file, as oneoff.sbatch sets GUARDS_BACKEND. Empty unless a caller sets
# it, and the scope and plain backends never pass it.
GUARDS_RUN_CAPPED_EXTRA=()

# guards_exec <stats_file> <rss_file> <gb> <timeout_s> <cpu> -- <command...>
# Run ONE example under both ceilings, and report what it used. Called from
# inside a worker, so it must be cheap and must not assume a terminal.
#
# Layered deliberately: run_capped stays OUTSIDE because it owns the timeout
# and the process-group kill; the cgroup scope goes INSIDE because only the
# kernel can enforce a ceiling that cannot be outrun by a fast allocation.
# With both, the ceiling holds at 0.25 s resolution in userspace AND
# immediately in the kernel.
#
# Exit status is the command's, 137 for the memory ceiling and 124 for the
# timeout. Under the srun backend the 137 of an OOM kill is this function's
# reading of the stats file (guards_oom_is_capped), not srun's status, which
# is 1 for any step the kernel OOM-killed in (the srun branch below). A
# node-wide kill in a job that shares its node keeps srun's 1, and so reads
# FAIL. It does NOT set the peak variables and does NOT delete the stats files
# -- call guards_collect for those, from the CURRENT shell.
#
# The split is not stylistic. Callers need the command's stdout, so they
# write `OUTPUT=$(guards_exec ...)`, and command substitution runs in a
# subshell: any variable this function set would be discarded the moment it
# returned.
guards_exec() {
    local stats="$1" rss="$2" gb="$3" tmo="$4" cpu="$5"
    shift 5
    [ "$1" = "--" ] && shift
    rm -f "$stats" "$rss"

    local rc
    if [ "${GUARDS_BACKEND:-plain}" = "srun" ]; then
        # ONE SLURM STEP PER EXAMPLE. SLURM picks the CPUs (--exact gives the
        # step exactly --cpus-per-task of them) and caps RAM at --mem; the
        # step's cgroup is the example's own, so scope_exec.sh reads its exact
        # peak and CPU time. run_capped.py runs INSIDE the step, where it can
        # see the example's processes (a step's tasks are children of
        # slurmstepd, not of srun) and kill them on the timeout; --scan
        # cgroup keeps its sampling off the CPU bill, and it treats the first
        # swapped page as the ceiling, since a step caps RAM and not swap.
        local mem_mib gres=()
        # The memory in MiB, because srun takes an integer, and a per-example
        # budget may not be one
        mem_mib=$(awk -v g="$gb" 'BEGIN { printf "%d", g * 1024 }')
        [ "${GUARDS_GPUS_PER_EXAMPLE:-0}" -gt 0 ] && gres=(--gres="gpu:$GUARDS_GPUS_PER_EXAMPLE")
        # run_capped.py writes "$rss.started" once the EXAMPLE has started (its
        # --started-file), not when the step starts, so that guards_collect can
        # tell an example that never started from one killed from outside
        # part-way through: both leave no peak file
        rm -f "$rss.started"
        # --export=ALL because a job submitted with --export=NONE hands that to
        # every srun inside it, and the step would lose SCOPE_STATS_FILE,
        # DISPLAY, the thread caps and SPINTROPY_FORCE_GPU. No --quiet, so that
        # what srun says about the step reaches the example's output; it is
        # captured, though, and saved only with a non-PASS row, so a step that
        # waits to be placed is not visible while it waits.
        #
        # --mpi=none because no example is an MPI program, and COSMOS's
        # MpiDefault=pmi2 puts PMI_FD, PMI_RANK and PMI_SIZE into every step.
        # MATLAB's pool workers inherit them, and in MATLAB R2025b SPMD --
        # distrib_dim, Composite -- then fails to start its own MPI: "The
        # client lost connection to worker 1".
        #
        # GUARDS_RSS_LIMIT_GB, when a caller sets it, is run_capped.py's limit on
        # SUMMED RSS, apart from the step's --mem. Summed RSS counts a runtime's
        # shared pages once per process (69% over the exact figure on one Spinach
        # example; guards_collect says why), so a job sized to its exact peak,
        # as a one-off job is, sets it higher and leaves CAPPED to the kernel's
        # limit and the swap trigger. Unset, it is the step's --mem.
        #
        # GUARDS_RUN_CAPPED_EXTRA, empty unless a caller sets it, follows
        # run_capped.py's own options and precedes the command.
        SCOPE_STATS_FILE="$stats" srun --exact --nodes=1 --ntasks=1 \
            --cpus-per-task="${GUARDS_CORES_PER_EXAMPLE:-1}" --mem="${mem_mib}M" "${gres[@]}" \
            --job-name=spintropy-ex --export=ALL --mpi=none \
            bash "$GUARDS_SCOPE_EXEC" "$GUARDS_PYTHON" "$GUARDS_RUN_CAPPED" --scan cgroup \
                --limit-gb "${GUARDS_RSS_LIMIT_GB:-$gb}" --timeout "$tmo" --peak-file "$rss" \
                --started-file "$rss.started" "${GUARDS_RUN_CAPPED_EXTRA[@]}" -- "$@"
        rc=$?
        # The kernel's verdict on an OOM kill, which srun's status does not
        # carry: slurmstepd sees the kill in the step's cgroup and records the
        # step OUT_OF_MEMORY, and srun exits 1, not 137, whatever scope_exec.sh
        # returned. So it is read from the stats file scope_exec.sh leaves, while it still
        # exists (guards_collect deletes it). If the kernel's victim was
        # scope_exec.sh's own bash there is no stats file, and srun's 1 stands
        # (not measured).
        if guards_oom_is_capped "$stats"; then
            rc=137
        fi
    elif [ "${GUARDS_USE_SCOPE:-0}" = "1" ]; then
        # A DETERMINISTIC unit name, so the scope can be stopped by name.
        #
        # This is not cosmetic. `systemd-run --scope` moves the payload into
        # a cgroup of its own, OUTSIDE the caller's process group, so
        # run_capped's process-group kill cannot reach it: when the harness
        # is killed the MATLAB reparents to init and keeps running, invisible
        # to every kill aimed at the runner. With a known unit name the
        # cleanup below is possible at all.
        #
        # --collect so a failed scope does not linger in systemd's unit list.
        local unit="spintropy-$$-$(date +%s%N)"
        SCOPE_STATS_FILE="$stats" "$GUARDS_PYTHON" "$GUARDS_RUN_CAPPED" \
            --limit-gb "$gb" --timeout "$tmo" --peak-file "$rss" \
            -- systemd-run --user --scope -q --collect --unit="$unit" \
               -p MemoryMax="${gb}G" -p MemorySwapMax=0 \
               bash "$GUARDS_SCOPE_EXEC" taskset -c "$cpu" "$@"
        rc=$?
        # Unconditional: on the happy path this is a no-op, and on every
        # other path it is the only thing that reaps the scope.
        systemctl --user stop "$unit.scope" >/dev/null 2>&1
    else
        "$GUARDS_PYTHON" "$GUARDS_RUN_CAPPED" \
            --limit-gb "$gb" --timeout "$tmo" --peak-file "$rss" \
            -- taskset -c "$cpu" "$@"
        rc=$?
    fi

    return $rc
}


# guards_collect <stats_file> <rss_file>
# Read what guards_exec left behind and set GUARDS_PEAK_KB,
# GUARDS_PEAK_PROCS, GUARDS_PEAK_SRC, GUARDS_CPU_S. MUST be called from the
# current shell, never inside $( ), or the values vanish with the subshell.
#
# CPU from the cgroup's cpu.stat, and available ONLY from there -- it is the
# column that makes a sequential row and a parallel row comparable, because a
# wall time means nothing without the core count beside it while CPU time
# means the same thing on any number of cores. Empty when the scope is
# unavailable, and carried as UNKNOWN rather than as zero.
#
# MEMORY from the cgroup when available: exact, and it charges each page to
# the cgroup that first touched it, so unlike summed RSS it does not count a
# runtime's shared text once per process.
#
# PROCESSES always from run_capped's tree walk, NEVER from cgroup pids.peak.
# The pids controller counts TASKS, threads included, and MATLAB is heavily
# threaded, so taking it would put two different quantities under one name.
#
# GUARDS_LAUNCHED and GUARDS_KILLED say what a MISSING peak file means. Under
# the srun backend run_capped.py runs INSIDE the step, so two different events
# leave none, and the "$rss.started" marker -- written by run_capped.py once the
# example's process exists -- tells them apart:
#
#   no marker      the example never started: SLURM refused the step, or the
#                  harness failed before launching it (a missing binary, a
#                  refused fork). GUARDS_LAUNCHED=0. The harness failed, not the
#                  example, and whatever refused this one will refuse the next.
#   marker         the example started and run_capped.py was killed from
#                  outside before it could report: `scancel <job>.<step>` on a
#                  hung example. GUARDS_KILLED=1. The example has no verdict,
#                  and the batch goes on without it.
#
# Neither may be written as a FAIL row: a row of any status marks the example
# done, and it would never be run.
guards_collect() {
    local stats="$1" rss="$2"
    GUARDS_LAUNCHED=1
    GUARDS_KILLED=0
    if [ ! -e "$rss" ]; then
        if [ -e "$rss.started" ]; then
            GUARDS_KILLED=1
        else
            GUARDS_LAUNCHED=0
        fi
    fi
    rm -f "$rss.started"
    GUARDS_PEAK_PROCS=$(awk '{print $2}' "$rss" 2>/dev/null)
    GUARDS_CPU_S=""
    if [ -s "$stats" ]; then
        GUARDS_PEAK_KB=$(awk '{print $1}' "$stats")
        GUARDS_PEAK_SRC="cgroup"
        # Field 3 is absent in a stats file written before CPU time was
        # recorded, and zero where the cpu controller is not delegated. Both
        # leave the column empty, because "we did not measure it" and "it used
        # none" are different claims and only one of them is true.
        GUARDS_CPU_S=$(awk '{ if (NF >= 3 && $3 > 0) printf "%.3f", $3 / 1000000 }' "$stats")
    else
        GUARDS_PEAK_KB=$(awk '{print $1}' "$rss" 2>/dev/null)
        GUARDS_PEAK_SRC="sampled"
    fi
    GUARDS_PEAK_KB="${GUARDS_PEAK_KB:-0}"
    GUARDS_PEAK_PROCS="${GUARDS_PEAK_PROCS:-0}"
    rm -f "$stats" "$rss"
}


# guards_roster_py <list_file>
# The Python paths of a corpus list, on stdout.
#
# Validation/corpus/roster.txt carries TWO tab-separated columns: the Python
# path, then the path of its .m counterpart under the reference tree,
# Spinach-main-live/. One column cannot be trusted to name both, because
# upstream renames things and the port need not follow at once. Every other
# list in the system is one column, and on one this is a no-op, so a caller
# handed a list from the outside need not know which shape it got. See
# scripts/lib/corpus.py for the full account.
guards_roster_py() {
    cut -f1 "$1"
}


# guards_roster_m <python_path>
# The .m counterpart of one example, relative to the reference tree, or
# nothing if the roster does not name it.
#
# The caller decides what an empty answer means. oneoff.sbatch treats it as
# "run it from the same relative path and let the missing-file branch record
# NOPAIR", which keeps a hand-picked list of examples working and still
# refuses to invent a pairing.
guards_roster_m() {
    awk -F'\t' -v k="$1" '$1 == k { print $2; exit }' \
        "$GUARDS_ROOT/Validation/corpus/roster.txt"
}


# THE HOLD-OUT LIST, Validation/corpus/infeasible.txt: examples no run of the
# corpus can finish, held out of it, each with its reason. Two TAB-separated
# columns, `example` (the roster's first column) and `why`, under a header row
# of those two names; `#` lines are comments. A held-out example runs as a
# dedicated job, which the file's own comments describe.

# guards_infeasible_keys <file> -> the examples it holds out, one per line.
# Skips comments, blank lines and the header (first field `example`); prints
# nothing when the file is absent. It does not check the file's form: a
# missing or malformed list is not refused here.
guards_infeasible_keys() {
    [ -f "$1" ] || return 0
    awk -F'\t' '/^#/ || /^[[:space:]]*$/ { next } $1 == "example" { next } { print $1 }' "$1"
}


# guards_select_tier <tier_spec> <out_file>
# Write the examples whose EFFECTIVE tier is in the comma-separated spec.
#
#   TIER=seconds                 just the fast ones
#   TIER=seconds,minutes         union -- an outer join over the two subsets
#   TIER=seconds,minutes,hours   everything with a tier
#   TIER=unknown                 the ones with neither measurement nor taxonomy
#   TIER=all                     the whole roster
#   TIER=fast                    alias for seconds
#
# EFFECTIVE TIER = measured if there is one, otherwise declared.
#
# The two bases are not equally trustworthy and the function says so rather
# than blending them silently: `measured` is this box, `declared` came from
# MATLAB timings on a different machine and is wrong for some of the examples
# that have since been measured. Selecting `minutes` therefore yields some
# examples known to take minutes and some merely believed to. The count of
# each is printed, because a run sized on the declared column can be out by a
# lot.
guards_select_tier() {
    local spec="$1" out="$2"
    local roster="$GUARDS_ROOT/Validation/corpus/roster.txt"
    local table="$GUARDS_ROOT/Validation/spintropy_runtimes.tsv"

    [ "$spec" = "fast" ] && spec="seconds"

    if [ "$spec" = "all" ]; then
        guards_roster_py "$roster" > "$out"
        echo "TIER=all: $(wc -l < "$out") examples (the whole roster)"
        return 0
    fi

    if [ ! -s "$table" ]; then
        echo "TIER=$spec needs $table, which does not exist yet." >&2
        return 1
    fi

    awk -F'\t' -v spec="$spec" '
        BEGIN {
            n = split(spec, w, ","); for (i = 1; i <= n; i++) want[w[i]] = 1
            # Where a lower bound goes. ">=seconds" means seconds OR SLOWER,
            # so the one stage it must NOT go in is the one named by its own
            # bound: it is promoted by one instead. If the example really is
            # that fast, a slower stage runs it early and wastes a little
            # scheduling; if it is not, the faster stage would have killed it
            # at the cap and produced nothing but the same bound over again.
            # Any stage using the cgroup clock records a cpu_s, and the row
            # then stops being a bound for good.
            up["seconds"] = "minutes"; up["minutes"] = "hours"; up["hours"] = "hours"
        }
        NR == 1 {
            # BY NAME, never by position. A column inserted into this table
            # would silently turn a hard-coded field number into another
            # column, and every example could fall through to the declared
            # taxonomy while the summary still said "timed on this box".
            for (i = 1; i <= NF; i++) col[$i] = i
            if (!("measured_tier" in col) || !("declared_tier" in col)) {
                print "runtime table has no measured_tier/declared_tier column" > "/dev/stderr"
                exit 1
            }
            next
        }
        {
            measured = $(col["measured_tier"]); declared = $(col["declared_tier"])
            if (measured ~ /^>=/) { tier = up[substr(measured, 3)]; basis = "bounded" }
            else if (measured != "-" && measured != "") { tier = measured; basis = "measured" }
            else if (declared != "-" && declared != "") { tier = declared; basis = "declared" }
            else { tier = "unknown"; basis = "unknown" }
            if (tier in want) { print $1 > OUT; count[basis]++ }
        }
        END {
            printf "TIER=%s: %d examples selected (%d timed on this box, %d promoted from a lower bound, %d by the declared taxonomy, %d with neither)\n",
                   spec, count["measured"] + count["bounded"] + count["declared"] + count["unknown"],
                   count["measured"] + 0, count["bounded"] + 0, count["declared"] + 0, count["unknown"] + 0
        }
    ' OUT="$out" "$table"

    if [ ! -s "$out" ]; then
        echo "TIER=$spec matched no examples." >&2
        return 1
    fi
    return 0
}


# guards_matlab_bin
# The MATLAB binary, or nothing at all. Echoes the path and returns 0 when
# this box has MATLAB; echoes nothing and returns 1 when it does not.
#
# MATLAB=none in host.conf is an explicit statement that the box has none, and
# is honoured without probing. That distinction matters: a box that has MATLAB
# installed somewhere unusual and a box that has none are different situations,
# and only one of them is fixed by editing a path.
#
# RESOLVED ONCE AND REMEMBERED. A caller that stores the answer back into
# MATLAB, for the scripts it starts to inherit, overwrites `none` with the empty
# string, so a probe on the NEXT call would find MATLAB again: `MATLAB=none`
# accepted and then ignored, silently, in the same run. Memoising removes the
# second answer rather than trying to keep two of them in step.
guards_matlab_bin() {
    if [ -z "${GUARDS_MATLAB_RESOLVED:-}" ]; then
        GUARDS_MATLAB_RESOLVED=1
        GUARDS_MATLAB_BIN=""
        case "${MATLAB:-}" in
            none|NONE) ;;
            "")
                local cand
                for cand in /usr/local/bin/matlab "$(command -v matlab 2>/dev/null)"; do
                    if [ -n "$cand" ] && [ -f "$cand" ] && [ -x "$cand" ]; then
                        GUARDS_MATLAB_BIN="$cand"; break
                    fi
                done ;;
            *)
                # A FILE, or a MATLAB ROOT. Lmod's matlab modules set MATLAB to
                # the root (/sw/pkg/matlab/R2025b on COSMOS), and `[ -x ]` alone
                # is true of a directory, so a root is taken only through its
                # bin/matlab.
                if [ -f "$MATLAB" ] && [ -x "$MATLAB" ]; then
                    GUARDS_MATLAB_BIN="$MATLAB"
                elif [ -d "$MATLAB" ] && [ -f "$MATLAB/bin/matlab" ] && [ -x "$MATLAB/bin/matlab" ]; then
                    GUARDS_MATLAB_BIN="$MATLAB/bin/matlab"
                fi ;;
        esac
    fi
    [ -n "$GUARDS_MATLAB_BIN" ] || return 1
    echo "$GUARDS_MATLAB_BIN"
}


# guards_status <exit_code> -> the verdict a ledger row carries for one
# example's exit status, as guards_exec returns it.
#
# 75 is run_capped.py's NO_VERDICT (EX_TEMPFAIL): its watchdogs saw no start
# line by the deadline, or a done line with no status stated before it, so the
# example reached no verdict of its own, and HARNESS has it run again. Only a
# caller that passes the watchdog options (GUARDS_RUN_CAPPED_EXTRA) can see it,
# as oneoff.sbatch does for a MATLAB side, and no example exits 75 by itself.
guards_status() {
    case "$1" in
        0)   echo PASS ;;
        137) echo CAPPED ;;
        124) echo TIMEOUT ;;
        75)  echo HARNESS ;;
        *)   echo FAIL ;;
    esac
}
