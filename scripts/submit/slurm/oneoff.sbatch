#!/bin/bash -l
#SBATCH --job-name=spintropy-oneoff
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5300M
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=tmp/slurm/oneoff/%x-%A_%a.out
#SPINTROPY-PARTITION: cpu
#
# ONE side of ONE example of the corpus, as one task of a job array, in an
# allocation of its own: the one-off sweep (scripts/oneoff_sweep.py describes
# it). oneoff_sweep.py writes the task lists and submits the arrays, with
# -c, --time and --array set per size and time band; submit this by hand only
# to test it:
#
#   bash scripts/submit/slurm/submit.sh -c 1 -t 0:25:00 --array=0-1 \
#       scripts/submit/slurm/oneoff.sbatch <RUNDIR> <task list>
#
# Each line of the task list is  side|example|stage|timeout_s|cores|attempt.
# The job runs the example on line SLURM_ARRAY_TASK_ID + 1 and writes ONE
# fragment, RUNDIR/frag/<side>/<flat>.a<attempt>.<job>.row: line 1 is the
# 13-field ledger row the runtime builders read (scripts/example_runtimes.py,
# scripts/matlab_runtimes.py), with field 10 `oneoff`; the lines after it are
# key=value facts about the job, among them the commit and the count of
# changed paths under src/ when it started (commit_start, src_dirty_start) and
# when it ended (commit, src_dirty), all four read in the repository THE
# CHECKOUT, below, names; the node's CPU model and kernel (cpu_model, kernel;
# "-" for one that cannot be read, which never fails the job); and the run's
# parallel pools (pool_opens, pool_s; THE POOL, below). HARNESS in field 1
# means the example never ran to a verdict, and the sweep retries it: field 13
# then says why (workdir or root, its MATLAB working root could not be built;
# memory, the job named none; src, src/ was not the sweep's commit when the job
# started; launched=0 or launched=1, its step never started or was killed from
# outside; no-verdict, run_capped.py's watchdogs found none, exit 75; gpu, a job
# of a GPU sweep could see no GPU).
#
# THE MEMORY. The example's step is given the job's memory (oneoff_job_mib in
# scripts/lib/oneoff_job.sh): SLURM_MEM_PER_CPU x SLURM_CPUS_PER_TASK, or
# SLURM_MEM_PER_NODE where a job has that instead. The --mem-per-cpu=5300M
# above, the sweep's 5300 MB a core, which is this site's number (COSMOS gives
# a job 5300 MB a CPU by default; MB_PER_CORE in scripts/lib/oneoff_sizing.py
# is the same number), is only the default: a --mem-per-cpu on
# sbatch's command line replaces it, and the step follows, so the sweep can
# give a job more memory than its cores carry, or fewer cores than its memory,
# by the memory per core it asks for. A --mem on the command line cannot: sbatch
# refuses it beside this line ("--mem, --mem-per-cpu, and --mem-per-gpu are
# mutually exclusive"). A job that names no positive amount is refused as
# HARNESS (memory).
#
# THE LOGS. The example's output goes to a log in the job's scratch, which
# SLURM wipes, and a capped copy of it is kept for every attempt (head and
# tail, at most 1 MiB; oneoff_keep_log): RUNDIR/<stage>/logs/<flat>.a<attempt>.
# <job>.log for a PASS, errors/<flat>.a<attempt>.<job>.err for any other
# verdict, and errors/<flat>.a<attempt>.<job>.launch.err for HARNESS. One
# attempt never overwrites another's. The log is read from its file, never
# from a shell variable: one of over 1 GiB killed the job script that held it
# in one (scripts/lib/oneoff_job.sh says how).
#
# THE POOL. A MATLAB side prints SPINTROPY_POOL_OPEN_S=<seconds> for every
# parallel pool a parpool call of its run opened, through
# scripts/matlab_benchmarks/pool_timing_shim/, which run_example.m puts on the
# path and which times MATLAB's own parpool call: the one Spinach's create.m
# makes, and an example's own. Every fragment, of either side and either
# device, says how many such lines the attempt's log holds (pool_opens) and the
# seconds they add up to, to three decimals (pool_s; "-" when there is none, or
# when one of them cannot be read as a number), after `kernel`
# (oneoff_pool_summary in scripts/lib/oneoff_job.sh). A fragment written before
# the example ran says pool_opens=0 and pool_s=-. The relay keeps both in
# RUNDIR/pool.tsv. They are read after the verdict's own facts and change none
# of them: not the row, not the captures, not the job's exit.
#
# A PYTHON SIDE PRINTS NO SUCH LINE YET, so its fragment says pool_opens=0 and
# pool_s=- whatever pool it built. The port builds its pool at the first
# parallel parfor(), not in create(), and the call that builds it returns when
# the worker processes are forked, before they have started, and the workers'
# own start-up follows inside the first parallel loop. No one call of the port
# is the counterpart of MATLAB's parpool, and which seconds stand for it is
# not decided.
#
# THE CHECKOUT. A job that starts while src/ is not the src/ of oneoff.conf's
# COMMIT runs nothing and books HARNESS (src), as the relay halts the sweep for
# it. git is asked of the repository this script was submitted from, or, when
# oneoff.conf has a SPINTROPY_REPO line, of the repository that line names:
# `oneoff_sweep.py start` writes it when the environment variable of that name
# names the checkout whose src/ the sweep watches, which a harness that is a
# repository of its own, with the package a separate checkout linked at src/,
# must do, since git asked of the harness sees nothing change behind the link.
# The fragment's commit_start, commit, src_dirty_start and src_dirty are then
# that repository's. A RUNDIR made by hand to test this script in a checkout
# whose src/ has changes may set SRC_CHECK='0' in its oneoff.conf; the fragment
# then says src_check=0. oneoff_sweep.py never writes that line. Only the
# conf's lines count: sbatch passes the submitting shell's whole environment to
# the job by default (--export=ALL), from the shell that started the sweep
# through the relay to every task, so the job unsets SRC_CHECK and
# SPINTROPY_REPO before it reads oneoff.conf.
#
# The job owns its allocation, so each example runs with its tooling's own
# defaults: Python's pool follows the CPU mask (SPINTROPY_SERIAL is left unset)
# and MATLAB keeps its own thread and pool defaults. The thread counts of BLAS
# and OpenMP are set to the allocation, because OpenBLAS otherwise sizes itself
# to the whole node. Python's output is unbuffered, so that a run killed at its
# timeout loses none of it.
#
# What the job does impose is the measurement: one srun step holding
# the job's memory (guards_exec), its cgroup's exact peak and CPU time
# (scope_exec.sh), and run_capped.py's timeout and memory verdicts. A step caps
# RAM but not swap, so without run_capped an example over its memory would swap
# until the time limit instead of reading CAPPED. A MATLAB side also gets
# run_capped.py's two watchdogs: a MATLAB that prints no MATLAB_RELEASE line in
# 600 s, or that has not exited 300 s after its COMPUTE_S line, is killed (the
# numbers and their basis are in run_capped.py's docstring).
#
# MATLAB runs Spinach from a copy of its own in the job's scratch
# (SPINTROPY_MATLAB_SPINACH_ROOT), so the tables and job storage Spinach writes
# beside its own code never reach the mirror or another job; Python's caches
# go to the job's scratch through SPINTROPY_CACHE, so that no two jobs share a
# cache and any table a run computes goes with its job. Captures are written in
# the job's scratch too, and published by rename only when the example ended by
# itself. The side's terminal output is published for every run that ended in
# PASS, FAIL, TIMEOUT or CAPPED, capped as the kept log is, to
# OUTPUT_ROOT/python-text or OUTPUT_ROOT/matlab-text under the capture's name,
# so that the two sides' texts pair as their captures do.
#
# THE GPU ARM. A RUNDIR whose oneoff.conf says DEVICE='gpu' (oneoff_sweep.py
# start --device gpu) is a GPU sweep: its arrays go to the GPU partition the
# conf records, with one GPU a job, at the CPUs and the memory a core that the
# CPU sweep gives the same example. With no DEVICE line the job is a CPU job,
# and nothing below applies to it. In a GPU job:
#
#   * the example's step is given the job's GPU (GUARDS_GPUS_PER_EXAMPLE=1, so
#     guards_exec adds --gres=gpu:1 to its srun);
#   * a Python side loads the host's GPU stack (host_env_setup python gpu). A
#     MATLAB side needs no switch: Spinach's own check finds the card;
#   * SPINTROPY_FORCE_GPU=1, which makes create() add the GPU to an example
#     that does not ask for it, is exported only for a Python side whose
#     example is a line of the conf's FORCE_GPU_LIST (start --force-gpu), and
#     one inherited from the submitting shell is unset for every other side;
#   * before the example starts the job must see a GPU (oneoff_gpu_name, which
#     asks nvidia-smi): if it sees none it runs nothing and books HARNESS (gpu),
#     with what nvidia-smi said kept as launch.err. A MATLAB side with no .m
#     is NOPAIR first, since it needs no card;
#   * the card is sampled every 5 s from just before the example's step to just
#     after it (oneoff_gpu_sampler_start and _stop in scripts/lib/oneoff_job.sh;
#     an EXIT trap stops a sampler that a killed job script leaves). The
#     sampler runs in this shell, not in the step, and whether this shell sees
#     the card while the step holds it is not measured. So a sampler
#     that cannot start, ends early or writes nothing changes neither the
#     example's verdict nor the job's exit: the fragment then says
#     gpu_samples=0 with gpu_util_max and gpu_peak_mib empty, and what the
#     sampler said, with the status it ended with, is kept as
#     RUNDIR/<stage>/errors/<flat>.a<attempt>.<job>.gpu-sampler.err, as is
#     anything a working sampler wrote on stderr;
#   * field 13 of a Python row is the device (oneoff_gpu_device in
#     scripts/lib/oneoff_job.sh), which scripts/example_runtimes.py reads into
#     gpu_used: gpu (create() printed "GPU initialized:"), gpu-fellback (it
#     printed "GPU not available" and ran on the CPU), gpu-noline (neither
#     line, and the GPU was forced on this side) or cpu (neither line, not
#     forced). A MATLAB row's field 13 is its release, as in a CPU sweep;
#   * the fragment gains key=value lines at its end: device=gpu, gpu_name,
#     gpu_samples, gpu_util_max (%) and gpu_peak_mib (the sampler's count, its
#     highest utilisation and its highest memory in use), gpu_forced (0 or 1),
#     and for a Python side gpu_backend (the name on the log's last
#     BACKEND_AT_EXIT line: gpu, cpu or -) and gpu_line (gpu when create()
#     printed "GPU initialized:", gpu-fellback when it printed "GPU not
#     available", none otherwise). The relay keeps them in RUNDIR/gpu.tsv.
#
# A GPU sweep's captures and plots go where a CPU sweep's do, under the conf's
# OUTPUT_ROOT, which oneoff_sweep.py start never lets be Validation/ for a GPU
# sweep.
#
# As with SRC_CHECK, only oneoff.conf names the device and the force list: a
# DEVICE, FORCE_GPU_LIST or FORCE_GPU_SOURCE inherited from the submitting shell
# is unset before the conf is read.

# READ WHOLE BEFORE ANY OF IT RUNS. bash reads a script as it executes it, so a
# copy rewritten in place while it runs would go on at the new text's old
# offset; inside one brace group, bash reads the whole of it first.
{
export SPINTROPY_JOB_SCRIPT=oneoff.sbatch
ulimit -Su hard 2>/dev/null
set -o pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
PROJDIR="$PWD"

RUNDIR="${1:?oneoff.sbatch: name the RUNDIR}"
LIST="${2:?oneoff.sbatch: name the task list}"
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?oneoff.sbatch: run it as an array task}"
LINE=$(sed -n "$((TASK_INDEX + 1))p" "$LIST")
IFS='|' read -r SIDE EXAMPLE STAGE TIMEOUT_S CORES ATTEMPT <<< "$LINE"

# The planner sized this job; a line that disagrees with it is refused before
# anything is measured
if [ -z "$EXAMPLE" ] || [ "$CORES" != "${SLURM_CPUS_PER_TASK:-}" ]; then
    echo "oneoff.sbatch: task $TASK_INDEX of $LIST reads '$LINE', and this job has ${SLURM_CPUS_PER_TASK:-no} CPUs" >&2
    exit 2
fi
# Only oneoff.conf may turn the start check off, so an SRC_CHECK that sbatch
# carried over from the submitting shell's environment is dropped first; and
# only oneoff.conf names the device and the force list of a GPU sweep, and the
# repository whose src/ the sweep watches
unset SRC_CHECK
unset DEVICE FORCE_GPU_LIST FORCE_GPU_SOURCE
unset SPINTROPY_REPO
# shellcheck source=/dev/null
. "$RUNDIR/oneoff.conf" || exit 1
# A conf with no DEVICE line is a CPU sweep's
DEVICE="${DEVICE:-cpu}"
if [ "$DEVICE" != "cpu" ] && [ "$DEVICE" != "gpu" ]; then
    echo "oneoff.sbatch: $RUNDIR/oneoff.conf names DEVICE='$DEVICE'; expected cpu or gpu" >&2
    exit 1
fi

# The thread counts of BLAS and OpenMP are the allocation's
export OMP_NUM_THREADS="$CORES" OPENBLAS_NUM_THREADS="$CORES" MKL_NUM_THREADS="$CORES"
export NUMEXPR_NUM_THREADS="$CORES" VECLIB_MAXIMUM_THREADS="$CORES"
unset SPINTROPY_SERIAL
# Python's output reaches the log as it is written: block-buffered, up to 8 KB
# of it would be lost at every kill
export PYTHONUNBUFFERED=1

GUARDS_LIB="$PROJDIR/scripts/lib/runner_guards.sh"
# shellcheck source=../../lib/runner_guards.sh
. "$GUARDS_LIB" || exit 1
# shellcheck source=../../lib/oneoff_job.sh
. "$PROJDIR/scripts/lib/oneoff_job.sh" || exit 1
GUARDS_BACKEND=srun
GUARDS_CORES_PER_EXAMPLE="$CORES"
GUARDS_GPUS_PER_EXAMPLE=0
# A GPU sweep: the step is given the job's GPU, and create() is told to use it
# only for a Python side on the sweep's force list
GPU_NAME=""
GPU_FORCED=0
GPU_SAMPLE_COUNT=0
GPU_UTIL_MAX=""
GPU_PEAK_MIB=""
if [ "$DEVICE" = "gpu" ]; then
    GUARDS_GPUS_PER_EXAMPLE=1
    if [ "$SIDE" = "python" ] && [ -n "${FORCE_GPU_LIST:-}" ]; then
        if [ ! -r "$FORCE_GPU_LIST" ]; then
            echo "oneoff.sbatch: the force list $FORCE_GPU_LIST of $RUNDIR/oneoff.conf cannot be read" >&2
            exit 1
        fi
        if grep -Fxq -- "$EXAMPLE" "$FORCE_GPU_LIST"; then
            GPU_FORCED=1
        fi
    fi
    if [ "$GPU_FORCED" = "1" ]; then
        export SPINTROPY_FORCE_GPU=1
    else
        unset SPINTROPY_FORCE_GPU
    fi
fi

# The job's own scratch: NAISS_TMP is the node-local directory this site,
# COSMOS, gives every job and wipes when it ends; a site without it names its
# job scratch in TMPDIR
SCRATCH_DIR="${NAISS_TMP:-${TMPDIR:?oneoff.sbatch: no job scratch}}/oneoff-$SLURM_JOB_ID"
mkdir -p "$SCRATCH_DIR/capture" || exit 1
FLAT=$(echo "$EXAMPLE" | tr '/' '_')
LOG="$SCRATCH_DIR/example.log"
FRAG_DIR="$RUNDIR/frag/$SIDE"
mkdir -p "$FRAG_DIR" "$RUNDIR/$STAGE/errors" "$RUNDIR/$STAGE/logs" || exit 1
# This attempt's own kept log, by its verdict
KEPT="$FLAT.a$ATTEMPT.$SLURM_JOB_ID"
LAUNCH_ERR="$RUNDIR/$STAGE/errors/$KEPT.launch.err"
STARTED_AT=$(date -Is)
# The node this job runs on, for the record; "-" for what cannot be read
CPU_MODEL=$(oneoff_cpu_model)
KERNEL=$(oneoff_kernel)
# The checkout this job starts on: the repository oneoff.conf names as
# SPINTROPY_REPO, or with no such line the one this script was submitted from
SRC_REPO="${SPINTROPY_REPO:-$PROJDIR}"
COMMIT_START=$(git -C "$SRC_REPO" rev-parse --short HEAD 2>/dev/null)
SRC_DIRTY_START=$(oneoff_src_dirty "$SRC_REPO")

# write_fragment <row> -- the one record this job leaves, by rename
write_fragment() {
    local frag="$FRAG_DIR/$FLAT.a$ATTEMPT.$SLURM_JOB_ID.row" pool_opens pool_s
    # What the log says of the run's pools, which is nothing before the run
    read -r pool_opens pool_s <<< "$(oneoff_pool_summary "$LOG")"
    {
        echo "$1"
        echo "side=$SIDE"
        echo "example=$EXAMPLE"
        echo "stage=$STAGE"
        echo "attempt=$ATTEMPT"
        echo "cores=$CORES"
        echo "timeout_s=$TIMEOUT_S"
        echo "task=${SLURM_ARRAY_JOB_ID}_$TASK_INDEX"
        echo "job=$SLURM_JOB_ID"
        echo "node=$(hostname -s)"
        echo "started=$STARTED_AT"
        echo "ended=$(date -Is)"
        echo "commit_start=$COMMIT_START"
        echo "src_dirty_start=$SRC_DIRTY_START"
        echo "src_check=${SRC_CHECK:-1}"
        echo "commit=$(git -C "$SRC_REPO" rev-parse --short HEAD 2>/dev/null)"
        echo "src_dirty=$(git -C "$SRC_REPO" --no-optional-locks status --porcelain -- src/ 2>/dev/null | wc -l)"
        echo "captures=${PUBLISHED:-0}"
        echo "cpu_model=$CPU_MODEL"
        echo "kernel=$KERNEL"
        echo "pool_opens=${pool_opens:-0}"
        echo "pool_s=${pool_s:--}"
        if [ "$DEVICE" = "gpu" ]; then
            echo "device=gpu"
            echo "gpu_name=$GPU_NAME"
            echo "gpu_samples=$GPU_SAMPLE_COUNT"
            echo "gpu_util_max=$GPU_UTIL_MAX"
            echo "gpu_peak_mib=$GPU_PEAK_MIB"
            echo "gpu_forced=$GPU_FORCED"
            if [ "$SIDE" = "python" ]; then
                echo "gpu_backend=$(oneoff_gpu_backend "$LOG")"
                echo "gpu_line=$(oneoff_gpu_line "$LOG")"
            fi
        fi
    } > "$frag.tmp" && mv "$frag.tmp" "$frag"
}

# require_gpu -- in a job of a GPU sweep, name the card the job can see, or book
# HARNESS (gpu) and end the job with nothing run. A CPU job passes untouched.
require_gpu() {
    [ "$DEVICE" = "gpu" ] || return 0
    if ! GPU_NAME=$(oneoff_gpu_name 2> "$SCRATCH_DIR/gpu.err"); then
        oneoff_keep_log "$SCRATCH_DIR/gpu.err" "$LAUNCH_ERR"
        write_fragment "HARNESS|$EXAMPLE|-|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|gpu"
        echo "HARNESS: $SIDE $EXAMPLE (a job of a GPU sweep that can see no GPU: $(cat "$SCRATCH_DIR/gpu.err"))"
        exit 0
    fi
    echo "gpu        : $GPU_NAME (forced on this side: $GPU_FORCED)"
}

# sample_gpu -- in a job of a GPU sweep, sample the card from here until
# oneoff_gpu_sampler_stop; <at exit> is what else the job's EXIT trap runs
sample_gpu() {
    [ "$DEVICE" = "gpu" ] || return 0
    # shellcheck disable=SC2064
    trap "oneoff_gpu_sampler_stop${1:+; $1}" EXIT
    oneoff_gpu_sampler_start "$SCRATCH_DIR/gpu-samples.csv" "$SCRATCH_DIR/gpu-sampler.stderr"
}

# The step's memory is the job's; run_capped's summed-RSS limit is twice that,
# so that the kernel's limit and the swap trigger decide CAPPED
if ! MIB=$(oneoff_job_mib 2> "$SCRATCH_DIR/memory.err"); then
    oneoff_keep_log "$SCRATCH_DIR/memory.err" "$LAUNCH_ERR"
    write_fragment "HARNESS|$EXAMPLE|-|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|memory"
    echo "HARNESS: $SIDE $EXAMPLE (no memory to give the step: $(cat "$SCRATCH_DIR/memory.err"))"
    exit 0
fi
GB=$(awk -v m="$MIB" 'BEGIN { printf "%.10f", m / 1024 }')
export GUARDS_RSS_LIMIT_GB
GUARDS_RSS_LIMIT_GB=$(awk -v g="$GB" 'BEGIN { printf "%.10f", 2 * g }')

echo "job        : $SLURM_JOB_ID (array ${SLURM_ARRAY_JOB_ID}_$TASK_INDEX) on $(hostname -s), $CORES CPU(s), $MIB MiB"
echo "example    : $SIDE $EXAMPLE (stage $STAGE, attempt $ATTEMPT, timeout ${TIMEOUT_S}s)"
echo "started    : $STARTED_AT, at $COMMIT_START with $SRC_DIRTY_START changed path(s) under src/"
if [ -n "${SPINTROPY_REPO:-}" ]; then
    echo "watched    : src/ of $SPINTROPY_REPO (SPINTROPY_REPO in oneoff.conf)"
fi

# A src/ that is not the sweep's commit runs code the sweep did not start at
if [ "${SRC_CHECK:-1}" != "0" ] && MOVED=$(oneoff_src_moved "$SRC_REPO" "${COMMIT:-}" "$SRC_DIRTY_START"); then
    printf '%s\n' "$MOVED" > "$SCRATCH_DIR/src.err"
    oneoff_keep_log "$SCRATCH_DIR/src.err" "$LAUNCH_ERR"
    write_fragment "HARNESS|$EXAMPLE|-|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|src"
    echo "HARNESS: $SIDE $EXAMPLE (src/ is not that of COMMIT ${COMMIT:-unnamed}; nothing was run)"
    exit 0
fi

if [ "$SIDE" = "python" ]; then
    # Python's environment, with the GPU stack once a GPU job has named its card
    require_gpu
    if [ "$DEVICE" = "gpu" ]; then
        host_env_setup python gpu || exit 1
    else
        host_env_setup python || exit 1
    fi
    # Python's caches live and die with the job
    export SPINTROPY_CACHE="$SCRATCH_DIR/spintropy-cache"
    mkdir -p "$SCRATCH_DIR/cwd"
    CAPTURE_DEST="$OUTPUT_ROOT/python-data"
    mkdir -p "$OUTPUT_ROOT/python-plots"
    sample_gpu
    START=$(date +%s.%N)
    guards_exec "$SCRATCH_DIR/stats" "$SCRATCH_DIR/rss" "$GB" "$TIMEOUT_S" "" \
        -- "$PROJDIR/.venv/bin/python" "$PROJDIR/scripts/run_example.py" \
           "$PROJDIR/src/spintropy/examples/$EXAMPLE" --plots-dir "$OUTPUT_ROOT/python-plots" \
           --workdir "$SCRATCH_DIR/cwd" --capture-dir "$SCRATCH_DIR/capture" > "$LOG" 2>&1
    EXIT_CODE=$?
else
    # The .m the roster pairs with this example; none in the mirror is NOPAIR
    RELM=$(guards_roster_m "$EXAMPLE")
    [ -n "$RELM" ] || RELM="$EXAMPLE"
    RELM="${RELM%.py}.m"
    if [ ! -f "$PROJDIR/Spinach-main-live/examples/$RELM" ]; then
        write_fragment "NOPAIR|$EXAMPLE|0|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|-"
        echo "NOPAIR: no $RELM in Spinach-main-live/examples"
        exit 0
    fi
    require_gpu
    host_env_setup matlab || exit 1
    trap 'host_env_teardown' EXIT
    # MATLAB's preferences, and beside them the job storage of any pool it
    # starts by itself, in the job's scratch: measured in R2025b, both follow
    # MATLAB_PREFDIR, and by default both are in ~/.matlab, shared by every
    # MATLAB job on every node
    export MATLAB_PREFDIR="$SCRATCH_DIR/matlab-prefdir"
    mkdir -p "$MATLAB_PREFDIR"
    MATLAB_BIN=$(guards_matlab_bin) || { echo "oneoff.sbatch: no MATLAB" >&2; exit 1; }
    # The example's working root from the sweep's template, then Spinach's code
    # copied in over the links workdir() makes to the mirror, so that this job
    # runs a Spinach of its own
    ROOT="$SCRATCH_DIR/root"
    "$PROJDIR/.venv/bin/python" "$PROJDIR/scripts/instrument_examples.py" workdir \
        "$TEMPLATE" "$RELM" "$ROOT" > "$SCRATCH_DIR/workdir.log" 2>&1 || {
        oneoff_keep_log "$SCRATCH_DIR/workdir.log" "$LAUNCH_ERR"
        write_fragment "HARNESS|$EXAMPLE|-|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|workdir"
        exit 0
    }
    for entry in etc experiments interfaces kernel fix_path.m; do
        if [ ! -L "$ROOT/$entry" ] || ! rm -f "${ROOT:?}/$entry" ||
            ! cp -r "$PROJDIR/Spinach-main-live/$entry" "$ROOT/$entry"; then
            echo "the working root's $entry is not a link to replace, or its copy failed" > "$LAUNCH_ERR"
            write_fragment "HARNESS|$EXAMPLE|-|0.0|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|root"
            exit 0
        fi
    done
    export SPINTROPY_MATLAB_WORKDIR="$ROOT" SPINTROPY_MATLAB_SPINACH_ROOT="$ROOT"
    CAPTURE_DEST="$OUTPUT_ROOT/matlab-data"
    mkdir -p "$OUTPUT_ROOT/matlab-plots"
    DRIVER_DIR="$PROJDIR/scripts/matlab_benchmarks"
    # run_capped.py's watchdogs, on the log: no MATLAB_RELEASE line by 600 s,
    # or no exit 300 s after COMPUTE_S, and MATLAB is killed
    GUARDS_RUN_CAPPED_EXTRA=(--watch-file "$LOG" --start-pattern '^MATLAB_RELEASE ' --start-deadline 600
        --done-pattern '^COMPUTE_S ' --exit-grace 300)
    sample_gpu host_env_teardown
    START=$(date +%s.%N)
    guards_exec "$SCRATCH_DIR/stats" "$SCRATCH_DIR/rss" "$GB" "$TIMEOUT_S" "" \
        -- "$MATLAB_BIN" -batch \
        "addpath('$DRIVER_DIR'); run_example('$ROOT/examples/$RELM','$OUTPUT_ROOT/matlab-plots','$SCRATCH_DIR/capture')" \
        > "$LOG" 2>&1
    EXIT_CODE=$?
fi
END=$(date +%s.%N)

# A GPU sweep's sampler stops with the step, and its samples are summed here.
# One that gave no sample, or said anything on stderr, leaves a note beside the
# attempt's logs, and changes nothing else: not the verdict, not the job's exit
if [ "$DEVICE" = "gpu" ]; then
    oneoff_gpu_sampler_stop
    read -r GPU_SAMPLE_COUNT GPU_UTIL_MAX GPU_PEAK_MIB <<< "$(oneoff_gpu_summary "$SCRATCH_DIR/gpu-samples.csv")"
    GPU_SAMPLE_COUNT="${GPU_SAMPLE_COUNT:-0}"
    if [ "$GPU_SAMPLE_COUNT" = "0" ] || [ -s "$SCRATCH_DIR/gpu-sampler.stderr" ]; then
        {
            echo "oneoff.sbatch: the GPU sampler gave $GPU_SAMPLE_COUNT sample(s) and ended with status" \
                "${ONEOFF_GPU_SAMPLER_STATUS:-unknown} (143 is this job's own stop); its stderr follows"
            cat "$SCRATCH_DIR/gpu-sampler.stderr" 2>/dev/null
        } > "$SCRATCH_DIR/gpu-sampler.note"
        oneoff_keep_log "$SCRATCH_DIR/gpu-sampler.note" "$RUNDIR/$STAGE/errors/$KEPT.gpu-sampler.err"
        echo "gpu sampler: $GPU_SAMPLE_COUNT sample(s), status ${ONEOFF_GPU_SAMPLER_STATUS:-unknown}"
    fi
fi

# In this shell, never inside a command substitution (guards_collect)
guards_collect "$SCRATCH_DIR/stats" "$SCRATCH_DIR/rss"
ELAPSED=$(awk -v a="$START" -v b="$END" 'BEGIN { printf "%.1f", b - a }')

# No verdict: the example never started, or its step was killed from outside
if [ "$GUARDS_LAUNCHED" = "0" ] || [ "$GUARDS_KILLED" = "1" ]; then
    oneoff_keep_log "$LOG" "$LAUNCH_ERR"
    write_fragment "HARNESS|$EXAMPLE|$EXIT_CODE|$ELAPSED|$TIMEOUT_S|0.0|-|0|-|oneoff|-|$CORES|launched=$GUARDS_LAUNCHED"
    echo "HARNESS: $SIDE $EXAMPLE (launched=$GUARDS_LAUNCHED killed=$GUARDS_KILLED exit=$EXIT_CODE)"
    exit 0
fi

STATUS=$(guards_status "$EXIT_CODE")
PEAK_MB=$(awk -v kb="$GUARDS_PEAK_KB" 'BEGIN { printf "%.1f", kb / 1024 }')
COMPUTE_S=$(oneoff_compute_s "$LOG")
if [ "$SIDE" = "python" ]; then
    LAST="cpu"
    # A GPU sweep's row says what the run itself said of the GPU
    if [ "$DEVICE" = "gpu" ]; then
        LAST=$(oneoff_gpu_device "$LOG" "$GPU_FORCED")
    fi
else
    LAST=$(oneoff_release "$LOG")
fi

# No verdict either: run_capped.py's watchdogs saw no start line by the
# deadline, or a done line with no status stated before it (exit 75)
if [ "$STATUS" = "HARNESS" ]; then
    oneoff_keep_log "$LOG" "$LAUNCH_ERR"
    write_fragment "HARNESS|$EXAMPLE|$EXIT_CODE|$ELAPSED|$TIMEOUT_S|$PEAK_MB|$COMPUTE_S|$GUARDS_PEAK_PROCS|$GUARDS_PEAK_SRC|oneoff|$GUARDS_CPU_S|$CORES|no-verdict"
    echo "HARNESS: $SIDE $EXAMPLE (no verdict: exit $EXIT_CODE after ${ELAPSED}s)"
    exit 0
fi

# The captures, published only when the example ended by itself, since a
# capture written in place by a run killed part-way would otherwise be
# compared: not on a timeout (124), nor at the memory ceiling (137), which is
# run_capped.py's kill on summed RSS or on swap, scope_exec.sh's swap verdict,
# or an OOM kill that guards_exec reads as the job's own from the stats file,
# since srun exits 1 for any step the kernel OOM-killed in. A node-wide OOM kill
# in a job that shares its node keeps srun's 1, reads FAIL, and its captures
# are published (guards_oom_is_capped)
PUBLISHED=0
if [ "$EXIT_CODE" != "124" ] && [ "$EXIT_CODE" != "137" ]; then
    mkdir -p "$CAPTURE_DEST"
    for file in "$SCRATCH_DIR/capture"/*; do
        [ -f "$file" ] || continue
        name=$(basename "$file")
        cp "$file" "$CAPTURE_DEST/.$name.$SLURM_JOB_ID.part" &&
            mv "$CAPTURE_DEST/.$name.$SLURM_JOB_ID.part" "$CAPTURE_DEST/$name" &&
            PUBLISHED=$((PUBLISHED + 1))
    done
fi

# This attempt's log, capped: logs/ for a PASS, errors/ for any other verdict
if [ "$STATUS" = "PASS" ]; then
    oneoff_keep_log "$LOG" "$RUNDIR/$STAGE/logs/$KEPT.log"
else
    oneoff_keep_log "$LOG" "$RUNDIR/$STAGE/errors/$KEPT.err"
fi

# The side's terminal output, under its capture's name, for the verdicts the
# header names: a failed or stopped run's text says where it got to. The last
# attempt to publish wins; a failed publish is only said on this job's output
TEXT_DEST="$OUTPUT_ROOT/$SIDE-text"
TEXT_NAME=$(echo "${EXAMPLE%.*}" | sed 's|/|__|g')
mkdir -p "$TEXT_DEST" && oneoff_keep_log "$LOG" "$TEXT_DEST/$TEXT_NAME.txt" ||
    echo "oneoff.sbatch: the terminal output of $SIDE $EXAMPLE could not be published to $TEXT_DEST"
write_fragment "$STATUS|$EXAMPLE|$EXIT_CODE|$ELAPSED|$TIMEOUT_S|$PEAK_MB|$COMPUTE_S|$GUARDS_PEAK_PROCS|$GUARDS_PEAK_SRC|oneoff|$GUARDS_CPU_S|$CORES|$LAST"
echo "$STATUS: $SIDE $EXAMPLE (${ELAPSED}s wall, ${COMPUTE_S}s compute, ${PEAK_MB} MB $GUARDS_PEAK_SRC, cpu ${GUARDS_CPU_S:-?} s, $PUBLISHED capture(s))"
exit 0
}
