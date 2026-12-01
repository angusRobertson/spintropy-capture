#!/bin/bash
# Run upstream's oracle test suite in BOTH languages and tabulate the result.
#
#   bash scripts/run_test_parity.sh
#
# One mode, no arguments. Runs every test of Spinach-main-live/tests/ under
# MATLAB, runs their ports under pytest, joins the two recordings, writes
# Validation/test_parity.tsv and prints the summary.
#
# EXIT 6 means the MATLAB stage changed a TRACKED file of Spinach-main-live/,
# which nothing here restores, because the mirror is the reference
# (scripts/lib/mirror_guard.sh). The table is still written. 6 takes the place
# of compare_tests.py's 0 or 1 only; any other status is kept.
#
# This is the tests/ counterpart of what scripts/oneoff_sweep.py and
# compare_corpus.py do for examples/. The difference is what
# gets compared: an example declares named outputs through spinach_capture()
# and the two arrays are diffed, whereas a test declares an ANALYTIC
# REFERENCE and reports its distance from it. So the comparable quantity here
# is the per-check error norm, which both sides now record:
#
#   MATLAB   test_close.m appends 'PASS: <label>, error=..., tolerance=...'
#            to result.messages -- it always has
#   Python   -p spintropy._testrecord wraps the same two helpers and records
#            the same numbers, without changing the ports
#
# WORST-CASE PROCESS COUNT: 2 measured, bounded by TASKSET_CPUS at |mask|+1
#
# Every multi-example run states this arithmetic first, because create.m
# calls parpool() explicitly, so each MATLAB process can start a pool of its
# own and the count of outer workers is not the count of processes.
#
# This suite DOES reach create(): through a shared fixture,
# tests/lib/test_spin_system.m, so a grep of the test files alone finds no
# call and is wrong, and from a few test files directly. The fixture sets
# sys.parallel={'local',1} and the direct callers {'processes',1}, so create.m
# runs parpool(c,1): one pool of ONE worker, reused for the whole run
# (IdleTimeout=Inf). Peak 2 MATLAB processes. The Python side runs with
# SPINTROPY_SERIAL=1 and is 1 process, and the two stages are SEQUENTIAL.
#
# TASKSET_CPUS is the bound if upstream ever changes that, and is still the
# only fan-out cap. Measured in MATLAB R2025b, a pool that ignores the fixture
# takes exactly 4 workers under a 4-CPU mask, one per CPU in the mask, so a
# pool here does not exceed |mask| workers plus the head. With four CPUs the
# ceiling is therefore 5 processes.
#
# Overridable: TASKSET_CPUS, TIMEOUT_SECS, MATLAB_JSON, PYTHON_JSON

# The soft thread limit goes to the hard one before anything forks: a shell
# that starts already over its inherited limit dies at its first fork.
# Builtins only; what was inherited is kept for the report (guards_raise_nproc).
if [ -z "${SPINTROPY_NPROC_INHERITED:-}" ]; then
    while read -r _k1 _k2 _soft _rest; do
        if [ "$_k1 $_k2" = "Max processes" ]; then export SPINTROPY_NPROC_INHERITED="$_soft"; break; fi
    done < /proc/self/limits 2>/dev/null
fi
ulimit -Su hard 2>/dev/null

# READ WHOLE BEFORE ANY OF IT RUNS. bash reads a script as it executes it, so
# rewriting this file while a run is using it -- in place, as a Python
# write_text does -- makes that run read the new text at its old offset. A
# compound command is parsed in full before it runs, so everything from here to
# the closing brace at the end of the file is in memory first, and no edit
# reaches a running copy.
{
PROJDIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$PROJDIR/.venv/bin/python"
DRIVER_DIR="$PROJDIR/scripts/matlab_benchmarks"
GUARDS_LIB="$PROJDIR/scripts/lib/runner_guards.sh"
# shellcheck source=lib/runner_guards.sh
. "$GUARDS_LIB"
# What a MATLAB run leaves in the mirror, and what is done about each kind
MIRROR_LIB="$PROJDIR/scripts/lib/mirror_guard.sh"
# shellcheck source=lib/mirror_guard.sh
. "$MIRROR_LIB" || exit 2

# Resolved by the guards, not by a constant here: scripts/host.conf is the one
# place a box's MATLAB path is written. Probe order is $MATLAB, then
# /usr/local/bin/matlab, then PATH.
MATLAB_BIN="$(guards_matlab_bin)"

# Four CPUs is generous for one single-threaded process; the pin exists to
# bound the run on a shared box, not to size it. The first four CPUs this
# process OWNS, not 0-3: inside a SLURM job those can be any four, and
# `taskset -c 0-3` is then "Invalid argument". On a box without a scheduler it
# is 0-3.
TASKSET_CPUS="${TASKSET_CPUS:-$(guards_first_cpus 4)}"

# A hang, not a slow suite: measured, 120 MATLAB tests took 425 s of test
# time between them, and the Python stage 204 s. The whole MATLAB suite is one
# process, so this cap covers every test together and losing it costs the
# whole recording.
TIMEOUT_SECS="${TIMEOUT_SECS:-3600}"

OUT_DIR="$PROJDIR/tmp/test_parity"
MATLAB_JSON="${MATLAB_JSON:-$OUT_DIR/matlab.json}"
PYTHON_JSON="${PYTHON_JSON:-$OUT_DIR/python.json}"

# tmp/ and never /tmp: /tmp is on the machine's root disk, which is shared
# and can fill, and MATLAB's tempdir follows TMPDIR, as measured in R2025b.
# Inside a job, the job's own scratch (GUARDS_SCRATCH_ROOT from the host
# profile, $NAISS_TMP on COSMOS).
mkdir -p "$OUT_DIR"
export TMPDIR="${GUARDS_SCRATCH_ROOT:-$PROJDIR/tmp}"

echo "=============================================================="
echo " oracle test parity -- Spinach-main-live/tests vs src/spintropy/tests"
echo "=============================================================="
echo "  host              : $(hostname -s 2>/dev/null || echo unknown)"
echo "  matlab            : ${MATLAB_BIN:-NONE}"
echo "  python            : $PYTHON"
echo "  cpus              : $TASKSET_CPUS"
echo "  timeout per stage : ${TIMEOUT_SECS}s"
# nproc under the mask rather than arithmetic on the string: it handles every
# spelling taskset accepts -- '3', '0-3', '0-3,8-11' -- by measuring what the
# mask actually admits, which is the quantity the bound is about anyway.
echo "  worst-case procs  : 2 measured, $((1 + $(taskset -c "$TASKSET_CPUS" nproc))) bounded by the cpu mask"
echo "  recordings        : ${MATLAB_JSON#"$PROJDIR"/}"
echo "                      ${PYTHON_JSON#"$PROJDIR"/}"
echo

if [ -z "$MATLAB_BIN" ]; then
    echo "ERROR: no MATLAB on this box, so half the comparison cannot be made." >&2
    echo "       Probed \$MATLAB, /usr/local/bin/matlab, then PATH." >&2
    exit 2
fi

# On a host whose compute goes through SLURM, only inside a job of it.
guards_require_scheduler || exit 2

# A display for MATLAB's figures. R2025b on a COSMOS compute node has none, and
# its first figure then aborts MATLAB (scripts/hosts/cosmos.sh), while upstream's
# tests draw figures -- test_plotting_helpers_offscreen.m among them. The whole
# suite is ONE MATLAB process, so one such abort would lose every recording.
# The profile starts a virtual X server when DISPLAY is unset, and stops it here
# on exit; on a host with a display it does nothing.
host_env_setup matlab || exit 2
trap 'host_env_teardown' EXIT

# Stale recordings from an earlier run would silently be joined against a
# fresh one from the other language, and the table would look complete.
rm -f "$MATLAB_JSON" "$PYTHON_JSON"

# ---------------------------------------------------------------- MATLAB ---
# The MATLAB stage WRITES INTO THE VENDORED MIRROR.
#
# Spinach's caching kernel functions build their cache path beside their own
# .m file, from `mfilename('fullpath')`, and save into it inside a `try` that
# does not insist. `tests/kernel/test_cache_temp_scratch.m` calls
# `sle_operators`, so every run of this script leaves an untracked .mat in
# Spinach-main-live/kernel/cache/. The mirror must stay byte-identical to
# upstream -- it is the reference, and a dirty mirror cannot be fast-forwarded
# to a new upstream release, so a file this script created would block the
# next update.
#
# So the mirror's state is recorded BEFORE the stage and seen to after it, by
# scripts/lib/mirror_guard.sh; its header says what is done about each kind of
# write, and why. In short:
#   - an untracked file the stage adds is removed. Deleting is safe and is not
#     a guess: these files are regenerated on demand by the function that
#     wrote them;
#   - the job storage create.m makes under scratch/ is removed when the stage's
#     output names it, and reported otherwise. Every create() of upstream's
#     suite is hushed -- tests/lib/test_spin_system.m sets sys.output='hush',
#     and so does each test that calls create() itself -- so nearly all of it
#     is reported, for a person to delete between runs, when no MATLAB job is
#     running and none of it can be a live pool's storage;
#   - a TRACKED file that changed is never restored, and makes the exit
#     status 6.
#
# Run from the EXIT trap too, so that it happens on EVERY exit: the timeout,
# no recording, a signal. Otherwise those paths would leave the cache in the
# mirror, and the stray would count as "untracked before" for every later run.
# The listings are NUL-separated and checked: a failed one turns the cleanup
# and the check off, and never widens the cleanup to every untracked file.
_MIRROR="$PROJDIR/Spinach-main-live"
_MIRROR_STATE="$OUT_DIR/mirror-state"
rm -rf -- "$_MIRROR_STATE"
if mirror_guard_begin "$_MIRROR" "$_MIRROR_STATE"; then
    _MIRROR_GUARD=1
else
    _MIRROR_GUARD=0
    echo "WARNING: could not list Spinach-main-live at the start of this run, so it will not clean up" >&2
    echo "         what it adds there, nor check its tracked files. Check it afterwards: git -C Spinach-main-live status" >&2
fi
# parity_mirror_check -- once per run: after the MATLAB stage, or at exit when
# the run ends before that call has finished. The job storage the stage's
# output names is removed and the rest reported, the untracked files it added
# are removed, and a tracked file it changed is reported on stderr and sets
# MIRROR_DIRTY, which the EXIT trap turns into status 6.
parity_mirror_check() {
    local outs=() record check_rc
    [ "${_MIRROR_GUARD:-0}" = 1 ] || return 0
    # The stage's output, once it has written any
    [ -f "$OUT_DIR/matlab_stdout.txt" ] && outs=("$OUT_DIR/matlab_stdout.txt")
    spinach_job_remove "$_MIRROR" "${outs[@]}"
    spinach_job_report "$_MIRROR" "$_MIRROR_STATE" "${outs[@]}"
    mirror_guard_untracked_restore "$_MIRROR" "$_MIRROR_STATE"
    # A changed tracked file: said, and remembered for the exit status
    record=$(mirror_guard_tracked_check "$_MIRROR" "$_MIRROR_STATE")
    check_rc=$?
    case "$check_rc:$record" in
        "1:mirror modified at "*)
            printf '%s\n' "$record" >&2
            MIRROR_DIRTY=1
            ;;
        0:*)
            ;;
        *)
            echo "WARNING: Spinach-main-live's tracked files could not be checked after the MATLAB stage; read git -C Spinach-main-live status" >&2
            ;;
    esac
    # Done, so the EXIT trap's call returns at once. Not before: a TERM during
    # the call above ends the script, and its EXIT trap must then finish this
    # check, not find it done
    _MIRROR_GUARD=0
}
# The EXIT trap ignores INT and TERM before anything else, or a signal during
# it ends it there, skipping the rest of the trap and losing the exit status
trap 'rc=$?; trap "" INT TERM; parity_mirror_check; host_env_teardown; [ "${MIRROR_DIRTY:-0}" = 1 ] && [ "$rc" -le 1 ] && rc=6; exit "$rc"' EXIT

echo "--- MATLAB: Spinach-main-live/tests via test_manifest() ---"
# tee rather than redirect: the stage takes minutes and silence for that long
# reads as a hang, but the per-test lines are also the only diagnosis available
# after the fact. PIPESTATUS[0] because tee's own status is not the one wanted.
timeout "$TIMEOUT_SECS" taskset -c "$TASKSET_CPUS" \
    "$MATLAB_BIN" -nodisplay -nosplash -batch \
    "addpath('$DRIVER_DIR'); run_test_parity('$MATLAB_JSON')" 2>&1 | tee "$OUT_DIR/matlab_stdout.txt"
MATLAB_STATUS=${PIPESTATUS[0]}

if [ "$MATLAB_STATUS" -eq 124 ]; then
    echo "ERROR: the MATLAB suite hit the ${TIMEOUT_SECS}s cap and was killed." >&2
    exit 3
fi
if [ ! -s "$MATLAB_JSON" ]; then
    echo "ERROR: MATLAB exited $MATLAB_STATUS and wrote no recording to $MATLAB_JSON." >&2
    exit 3
fi

# See to the mirror now rather than at exit -- the job storage, what the
# caching kernel functions dropped into it, and its tracked files -- so the
# Python stage below runs on a clean mirror; the EXIT trap covers the paths
# that leave earlier.
parity_mirror_check
echo

# ---------------------------------------------------------------- Python ---
# SPINTROPY_SERIAL=1 keeps parfor() on its serial path: the parallel one has
# deadlocked under the whole suite, for a reason not yet diagnosed, and a
# harness is the wrong place to find out.
#
# MPLBACKEND=Agg rather than relying on the absence of DISPLAY, so a run over
# X forwarding produces the same figure counts as a headless one -- several
# tests count open figures.
#
# --tb=line because a full traceback runs to tens of lines, which buries the
# summary this script exists to print. Nothing is lost: the exception message
# is recorded per check in the JSON and printed again beside each failing row
# below. For the full tracebacks, run the pytest command below on its own.
echo "--- Python: src/spintropy/tests via pytest ---"
SPINTROPY_TESTRECORD="$PYTHON_JSON" \
SPINTROPY_SERIAL=1 \
OMP_NUM_THREADS=1 \
MPLBACKEND=Agg \
timeout "$TIMEOUT_SECS" taskset -c "$TASKSET_CPUS" \
    "$PYTHON" -m pytest -p spintropy._testrecord "$PROJDIR/src/spintropy/tests" -q --tb=line 2>&1 |
    tee "$OUT_DIR/python_stdout.txt"
PYTEST_STATUS=${PIPESTATUS[0]}

if [ "$PYTEST_STATUS" -eq 124 ]; then
    echo "ERROR: the Python suite hit the ${TIMEOUT_SECS}s cap and was killed." >&2
    exit 4
fi
# 0 is all-passed and 1 is tests-failed; both are outcomes this harness
# tabulates. Anything else is pytest itself failing to run, which is not.
if [ "$PYTEST_STATUS" -gt 1 ] || [ ! -s "$PYTHON_JSON" ]; then
    echo "ERROR: pytest exited $PYTEST_STATUS without producing a usable recording." >&2
    echo "       2=interrupted, 3=internal error, 4=usage error, 5=no tests collected." >&2
    exit 4
fi
echo

# ------------------------------------------------------------ comparison ---
"$PYTHON" "$PROJDIR/scripts/compare_tests.py" "$MATLAB_JSON" "$PYTHON_JSON"
COMPARE_STATUS=$?

echo
echo "recordings kept at ${OUT_DIR#"$PROJDIR"/}/ -- throwaway, regenerated by the next run"

# Non-zero exactly when the two languages disagree about something, so this
# can gate a future check without anyone having to parse the table.
exit "$COMPARE_STATUS"
exit
}
