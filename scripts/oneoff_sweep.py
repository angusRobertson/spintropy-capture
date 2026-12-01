#!/usr/bin/env python3
"""The one-off sweep: the example corpus on COSMOS, each side of each example a
SLURM array task in an allocation of its own, sized to its memory.

    .venv/bin/python scripts/oneoff_sweep.py plan  [--only TIERS] [--examples FILE] [--verbose]
                                                   [--include-infeasible] [--sizes FILE]
                                                   [--device {cpu,gpu}] [--gpu-partition NAME]
                                                   [--sides {python,matlab,both}]
    .venv/bin/python scripts/oneoff_sweep.py start RUNDIR [--only TIERS] [--examples FILE]
                                                   [--output-root DIR] [--no-tables] [--keep-captures]
                                                   [--include-infeasible] [--sizes FILE] [--account NAME]
                                                   [--device {cpu,gpu}] [--gpu-partition NAME]
                                                   [--force-gpu FILE] [--tag NAME]
                                                   [--sides {python,matlab,both}]
    .venv/bin/python scripts/oneoff_sweep.py status RUNDIR
    .venv/bin/python scripts/oneoff_sweep.py stop RUNDIR [--arrays]

`start` writes RUNDIR/oneoff.conf, freezes the lists, moves the old captures,
figures and terminal output aside, renamed and never deleted, so that a comparison sees this
sweep's alone, and submits the RELAY, a 1-CPU job that does everything else
and queues its own next run every few minutes until nothing is owed. The relay
submits in waves and holds nothing between its runs, because SLURM's limit on
the jobs one user may queue counts every array task. One sweep runs at a time:
`start` refuses a new RUNDIR while a sweep of this user on the same device is
in the queue, a one-off sweep's or a whole-node sweep's (sweep_names), and a
resume while a relay is. One CPU sweep and one GPU sweep may run side by side:
their jobs carry different names (job_names), and they write to different
output roots. Each relay run:

  1. halts, writing RUNDIR/HALTED.txt, if the mirror is dirty or has moved, or
     if src/ differs from the commit the sweep started at (THE REPOSITORY
     WATCHED, below, says whose src/). What finished in the meantime stays in
     frag/, unrecorded, and nothing is staged;
  2. reads which of the sweep's tasks are still in the queue;
  3. merges the fragments the finished tasks left (scripts/submit/slurm/
     oneoff.sbatch writes one per task) into RUNDIR/attempts.tsv, and records a
     task that left none as LOST, or CANCELLED when SLURM cancelled it. It
     halts instead if most of the run's new attempts failed: the breaker;
  4. decides what each example still needs. Both sides run at one size, so
     that their times compare like for like: the memory class on the ladder
     1, 2, 4, 8, 16, 32, 48 cores, with a CPU floor, and each side has a cap
     of its own; scripts/lib/oneoff_sizing.py sizes both, by one rule for
     every example. A CAPPED side moves BOTH sides a rung up, and is final at
     the top; when the example moves up, a FAIL, and a TIMEOUT at its cap on
     more cores than one, keep their verdicts (reruns_when_moved_up, in that
     module, says why). A TIMEOUT below the side's cap is retried once at the
     cap; a HARNESS or LOST attempt is retried once;
  5. writes an example's two rows into the stage ledgers,
     RUNDIR/<n>-<side>-<tier>/results.txt (STAGES numbers them), once both
     sides have a verdict, and rebuilds the runtime tables from them. A
     rebuild that fails halts, and is tried again on the run after the resume;
  6. submits what is owed, as one array per side, size and time band, within
     MAX_CPUS CPUs (900) and MAX_JOBS jobs (270) in flight at once, and under
     MAX_SUBMIT, the 300 jobs SLURM lets one user queue (its MaxSubmit counts
     every array task). Every array asks for 5300 MiB a core, and the top rung
     for what one lu48 node holds, 243,696 MiB, and keeps off EXCLUDE_NODES.

THE SITE'S NUMBERS. The limits of step 6, the ladder's 48-core top, the 5300
MiB a core and the node kept off are those of the cluster this sweep was
written on, COSMOS, whose lu48 partition has 48-core nodes. They are constants
here (MAX_JOBS, MAX_CPUS, MAX_GPU_JOBS, MAX_SUBMIT, MAX_JOB_TIME_S,
EXCLUDE_NODES) and in scripts/lib/oneoff_sizing.py (LADDER, MB_PER_CORE,
TOP_RUNG_MB_PER_CORE, COSMOS_SINCE), and the job script's own default is its
`#SBATCH --mem-per-cpu=5300M` line: a reader on another cluster changes them
there.

After a halt a person reads HALTED.txt, puts it right, deletes any fragment
the fault wrote, removes the file and runs `start` again. A halt leaves
RUNDIR/halted_at.txt, so `start` knows that the resume follows one, and it
writes RUNDIR/resumed.txt: the finished tasks with no record, which that person
has judged. The next relay run records those without weighing them in the
breaker, and records one with no fragment as CANCELLED, so that its example
runs again. Tasks still running at the resume are weighed as usual, and a
resume after a plain `stop` exempts nothing.

Each side's time budget is a margin times its measured wall at its new size:
max(wall, cpu_s / cores) from its last PASS row, times 2 for a row measured on
this site (dated COSMOS_SINCE or later) and 3 for an older row, measured on
another machine, plus start-up, at least 15 minutes and at most the side's
cap; any other row gets the cap. A cap is 1 h, 3 h or 12 h by the side's own
tier, and 24 h, the longest, only after a TIMEOUT at a 12-hour cap or for a
need that 48 cores cannot finish in 12 h (oneoff_sizing.py says how). Arrays
are grouped by the band the budget falls in
(15 min, 1 h, 3 h, 12 h, 24 h), and each job asks for its band plus 10 minutes,
so that the job, not SLURM, records a timeout.

THE HOLD-OUT LIST. The examples of Validation/corpus/infeasible.txt are left
out of every list. With --include-infeasible, those that --examples names are
planned and run like any other; the flag is refused without --examples.

SIZES BY HAND. --sizes FILE, on `plan` and `start` and for either device, sets
the size and the cap of the examples it names, so that a CPU sweep can be given
what it takes to finish an example the rule sizes too small. Each line is
`example<TAB>cores<TAB>cap_seconds`; `#` lines, blank lines and a header row
whose first field is `example` are skipped. A named example starts at `cores`,
and BOTH its sides get `cap_seconds` as cap and as budget; its jobs ask for
exactly that cap plus BAND_SLACK_S, not for a band, since no band exceeds a
day. Refused: a name the plan does not hold, a name given twice, cores off
the ladder, a cap that is not a positive whole number of seconds, and a cap
that with the slack exceeds MAX_JOB_TIME_S. What a verdict does next is
unchanged: a CAPPED side still moves both sides a rung up, at the same cap.
`plan` prints each row it overrides. `start` writes the overridden values into
plan.tsv, copies the rows to RUNDIR/sizes.tsv, from which the relay knows the
examples whose jobs ask for their own cap, and names the file they came from
in oneoff.conf as SIZES_SOURCE.

THE ACCOUNT. `start --account NAME`, for either device, records ACCOUNT='NAME'
in oneoff.conf, and every array and every relay run of that RUNDIR is then
submitted with --account=NAME, which submit.sh leaves as given, whatever
environment a relay job inherits. Without the option nothing is recorded and
nothing is passed, and submit.sh names the account it finds itself:
HOST_SLURM_ACCOUNT, from the environment or from the git-ignored
scripts/host.conf (scripts/host.conf.example shows the line). No host profile
names an account. With neither, submit.sh would refuse every submission, so
`start` refuses such a sweep before it writes anything or moves any capture,
and names both ways to give an account; a resume of a RUNDIR that recorded no
ACCOUNT is refused the same way, before it writes anything. If submit.sh
refuses the relay anyway, `start` says why and exits non-zero, since the
sweep is then not running.

THE TAG. `start --tag NAME` makes the RUNDIR a side run: a few examples run
again while another sweep of the same device is still in the queue. Its relay
and tasks carry NAME at the end of their job names (job_names), so neither
sweep counts, cancels or waits on the other's jobs, and `start` looks only for
a side run of the same NAME in the queue. So that it cannot disturb the other
sweep, it is refused without an --output-root that is neither Validation/ nor
ValidationGPU/, and without --no-tables; it moves nothing aside. oneoff.conf
records TAG='NAME', and the relay, `status` and `stop` read the names from it.
NAME is 1 to 16 lower-case letters and digits.

THE GPU ARM. `start --device gpu` makes the RUNDIR a GPU sweep: the same plan
as a CPU sweep of the same examples (sizes, budgets and caps, read from
Validation/'s runtime tables and from the same --sizes file, so both arms
start an example at the same cores and the same memory a core), run a second
time on the host's GPU nodes. It may run beside a CPU sweep, never beside
another GPU sweep. What differs:

  * its relay and its tasks are named spintropy-relay-gpu and
    spintropy-oneoff-gpu, so that neither sweep counts, cancels or waits on
    the other's jobs;
  * oneoff.conf gains DEVICE='gpu'. A CPU sweep's conf has no DEVICE line, and
    a conf without one reads as cpu everywhere;
  * the output root is ValidationGPU/ unless --output-root names another, laid
    out as Validation/ is (python-data, matlab-data, python-plots,
    matlab-plots, python-text, matlab-text), so that the tooling that reads
    one reads the other. `start` refuses an output root that is Validation/,
    and moves the output root's old captures, figures and terminal output
    aside as it does Validation/'s for a CPU sweep, unless --keep-captures;
  * the runtime tables are built as for a CPU sweep, but into the output root:
    the relay runs the builders with SPINTROPY_RUNTIME_TABLE and
    MATLAB_RUNTIME_TABLE naming <output root>/spintropy_runtimes.tsv and
    <output root>/matlab_runtimes.tsv, so a GPU sweep never writes
    Validation/'s two. --no-tables turns them off, as for a CPU sweep;
  * every array names the sweep's GPU partition and --gres=gpu:1, and no
    --exclude: EXCLUDE_NODES are lu48 nodes. The partition is --gpu-partition
    NAME, or without it the host profile's (HOST_SLURM_GPU_PARTITION, read
    through runner_guards.sh when `start` runs, never typed here); `start`
    records it as GPU_PARTITION either way, and every array goes to the
    recorded one. --gpu-partition is refused without --device gpu;
  * at most MAX_GPU_JOBS tasks are in flight, beside the limits above;
  * --force-gpu FILE names the examples whose Python side runs with
    SPINTROPY_FORCE_GPU=1 (create() then adds the GPU to an example that does
    not ask for it). Each must be in the plan. The names are written to
    RUNDIR/force_gpu.txt, which the jobs read and oneoff.conf names as
    FORCE_GPU_LIST, beside FORCE_GPU_SOURCE, the file they came from;
  * field 13 of a Python row is the device the run reported (gpu,
    gpu-fellback, gpu-noline or cpu), which example_runtimes.py reads into
    gpu_used; a CPU sweep's is always cpu. Each job also writes what it saw of
    the card into its fragment (scripts/submit/slurm/oneoff.sbatch lists the
    lines), and the relay appends them to RUNDIR/gpu.tsv before it records the
    attempt, one row per fragment, in GPU_FIELDS' columns. attempts.tsv keeps
    its columns.

THE NODES. Every job, of either device, writes its node's CPU model and kernel
into its fragment, and the relay keeps them, with the job, the node and the
start, in RUNDIR/nodes.tsv (NODE_FIELDS), one row per fragment; "-" stands for
what a job could not read, and for a fragment that did not say.

THE POOL. Every job, of either device, writes into its fragment how many
parallel pools its run opened and the seconds their openings took together
(pool_opens and pool_s; scripts/submit/slurm/oneoff.sbatch says how each side
is timed), and the relay keeps them in RUNDIR/pool.tsv (POOL_FIELDS), one row
per fragment. pool_s is "-" for a run that opened no pool, and both are "-"
for a fragment that did not say or whose value is not a number.
Only a MATLAB side is timed so far: a Python side's row reads 0 and "-".
Nothing of a verdict reads either: attempts.tsv, the ledgers and the runtime
tables keep their columns.

`plan --device gpu`, with --gpu-partition or the profile's partition, prints
the partition and, when its nodes are allocated whole, what the first wave
reserves at a whole node a job: COSMOS's gpua100 is OverSubscribe=EXCLUSIVE,
so a job is charged its node's 48 CPUs however few it asks for.

THE REPOSITORY WATCHED. The sweep records a commit when it starts (COMMIT in
oneoff.conf), and the relay, and every job as it starts, check that src/ is
still that commit's: `git status` lists nothing under src/, and src/ at HEAD
does not differ from COMMIT's. git is asked of the repository these scripts
sit in, unless the environment variable SPINTROPY_REPO names another when
`start` runs: the git repository whose src/ is watched and whose commit is
recorded. A harness that is a repository of its own, with the package a
separate checkout linked at src/, sets it to that checkout, because git asked
of the harness's repository sees nothing change behind the link, and the check
would never fire. So `plan` and `start` refuse, before anything is written, a
harness whose src/ is a link while SPINTROPY_REPO is unset, and with it set,
a path that is not the root of a git repository, or has no commit or no src/
directory, or whose src/ is a link, or whose src/ is not where the harness's
src/ leads (paths compared resolved): the guard would then watch code that no
job runs. A harness whose src/ is a directory of its own, as in the repository
these scripts were written in, needs no variable. `start` then
records SPINTROPY_REPO='<its resolved path>' in oneoff.conf, with COMMIT its
commit and HARNESS_COMMIT the commit of the repository these scripts sit in,
and the relay and every job of that RUNDIR read the repository from the conf,
never from their own environment. With the variable unset or empty nothing is
added to the conf, and git is asked of the repository these scripts sit in.
A resume with a SPINTROPY_REPO that is not the one recorded is refused, as an
--account is.

ONE SIDE ALONE. `plan --sides python` and `start --sides python`, or `matlab`,
plan, price and run that side of each example and nothing of the other;
`--sides both`, and no --sides, is the sweep of both sides. It measures one
side again where the other side's captures, figures, text, ledger rows and
runtime-table rows stand: none of those is moved, rewritten or read, past the
runtime rows that size an example. `start` records SIDES='python' in
oneoff.conf, and the relay and `status` read the side from it; a conf with no
SIDES line is a sweep of both sides, everywhere. A resume takes the side from
the conf, and a --sides that names another choice than the one recorded is
refused, as an --account is. Where the sweep of both sides couples them, a
sweep of one side does this:

  * the size. An example starts at the size the rule gives from BOTH sides'
    runtime rows, as in a sweep of both, or at the cores --sizes names: the
    side run again gets the cores a run of the pair would give it. That is not
    by itself the cores the other side's standing row was measured at, so
    `plan` and `start` print the examples whose size differs from the `cores`
    of the other side's row, or that have no such row, in the runtime table
    this sweep's rows go beside: Validation/'s for a CPU sweep, the output
    root's for a GPU sweep (`plan`, which takes no output root, reads
    ValidationGPU/'s). --sizes sets a size to match;
  * a CAPPED side moves up alone, a rung at a time, and is final at the top.
    The other side is not run again, so its standing row is then at fewer
    cores than the new row. Each row records its cores (field 12 of a ledger
    row, `cores` in the runtime tables), and the relay and `status` list the
    examples that moved;
  * settling. An example is done when its one side has a verdict or is given
    up. Its one row is then written into that side's stage ledger, and only
    that side's runtime table is rebuilt;
  * what `start` moves. Where a sweep of both sides would move the output
    root's captures, figures and terminal output aside, both sides' at once
    (the paragraph after the usage lines), `start` refuses a single side without
    --keep-captures: the other side's would not be written again. With it
    nothing is moved, so whatever a new run does not publish again stays as it
    was, this side's old capture, figure or text among them, as in any sweep
    that keeps the captures. The ledger row says how each run ended;
  * the comparison and the composites. The sweep builds neither, with one side
    or with two. scripts/compare_corpus.py and scripts/compare_figures.py, run
    after it, pair this side's new output with the other side's standing one;
  * the mirror. A sweep with no MATLAB side stages no MATLAB template and does
    not watch Spinach-main-live, which none of its jobs reads; it watches
    src/, as every job of either side does when it starts. A sweep of the
    MATLAB side alone watches both, as a sweep of both sides does;
  * --force-gpu names Python sides, and is refused with --sides matlab.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from oneoff_sizing import (  # noqa: E402
    BAND_SLACK_S,
    CAPS,
    LADDER,
    SIDES,
    band_of,
    capped_is_final,
    mb_per_core,
    next_rung,
    other_side,
    plan_example,
    reruns_when_moved_up,
)

PROJDIR = Path(__file__).resolve().parent.parent
# The stages, a side of a tier each, numbered in this order as
# RUNDIR/<n>-<side>-<tier>: the whole-node sweep's order, so that both leave
# ledgers at the same paths. Its two stages for examples held back for their
# memory are absent, since a one-off job holds back nothing
STAGES = (
    ('python', 'seconds'),
    ('matlab', 'seconds'),
    ('python', 'minutes'),
    ('matlab', 'minutes'),
    ('matlab', 'hours'),
    ('python', 'hours'),
    ('python', 'unknown'),
    ('matlab', 'unknown'),
)
TIERS = ('seconds', 'minutes', 'hours', 'unknown')
# What --sides may name: one side, which is then the only one planned and run,
# or `both`, which is also the sweep that names none
SIDES_CHOICES = (*SIDES, 'both')
# The most tasks of the sweep in flight at once. This number is this site's,
# COSMOS's, chosen for its queue, as are MAX_CPUS, MAX_GPU_JOBS, MAX_SUBMIT,
# MAX_JOB_TIME_S and EXCLUDE_NODES below: another cluster changes them here
MAX_JOBS = 270
# The most CPUs of the sweep's tasks in flight at once
MAX_CPUS = 900
# The most tasks of a GPU sweep queued or running at once. SLURM holds how many
# run: on COSMOS this user's association allows three cards at a time on gpua40
# and two on gpua100. The rest wait in the queue, where they gain age
MAX_GPU_JOBS = 36
DEVICES = ('cpu', 'gpu')
# Where each device's sweep writes its captures and plots unless --output-root
# names another place, under the repository root. A GPU sweep's is laid out as
# a CPU sweep's is, so that the tooling that reads one reads the other
OUTPUT_ROOT_OF = {'cpu': 'Validation', 'gpu': 'ValidationGPU'}
# The longest a job may ask for: the MaxTime of lu48 and of gpua100,
# 7-00:00:00. A cap that --sizes gives must fit under it with its slack
MAX_JOB_TIME_S = 7 * 24 * 3600
SIZE_FIELDS = ('example', 'cores', 'cap_seconds')
# The jobs SLURM lets one user queue on this site (MaxSubmit, which counts every array task:
# beside one running job it accepted --array=0-298 and refused 0-299), and the room the relay
# leaves under it for the user's other jobs
MAX_SUBMIT = 300
SUBMIT_MARGIN = 20
RETRIES_HARNESS = 2
MAX_ATTEMPTS_PER_SIZE = 4
BREAKER_MIN = 10
RELAY_FAILURES_TO_HALT = 3
RELAY_NAME = 'spintropy-relay'
TASK_NAME = 'spintropy-oneoff'
# What a GPU sweep's job names add to the two above
GPU_NAME_SUFFIX = '-gpu'
# The whole-node sweep that writes each device's output root
WHOLE_NODE_NAME = {'cpu': 'spintropy-weekend', 'gpu': 'spintropy-weekend-gpu'}
RELAY_EVERY = '5minutes'
VERDICTS = ('PASS', 'FAIL', 'NOPAIR')
# What attempts.tsv keeps of each fragment, which record() then deletes:
# among them when the job started, and the checkout it started on
ATTEMPT_FIELDS = (
    'task',
    'side',
    'example',
    'stage',
    'attempt',
    'cores',
    'timeout_s',
    'status',
    'started',
    'resolved',
    'job',
    'node',
    'commit_start',
    'src_dirty_start',
    'src_check',
    'commit',
    'src_dirty',
    'row',
)
TASK_FIELDS = ('task', 'side', 'example', 'stage', 'attempt', 'cores', 'timeout_s', 'submitted')
# What nodes.tsv keeps of each fragment, of either device: the node the job ran
# on, its CPU model and its kernel, "-" for one the job did not say
NODE_FIELDS = ('task', 'job', 'node', 'cpu_model', 'kernel', 'started')
# What pool.tsv keeps of each fragment, of either device: the parallel pools
# the run opened and the seconds their openings took together, "-" for what
# the fragment did not say
POOL_FIELDS = ('task', 'example', 'side', 'device', 'pool_opens', 'pool_s')
# The builder of each side's runtime table
BUILDER_OF = {'python': 'example_runtimes.py', 'matlab': 'matlab_runtimes.py'}
# The variable that moves each builder's runtime table off Validation/, and the
# table's name there, which a GPU sweep keeps under its own output root
TABLE_OF_BUILDER = {
    'example_runtimes.py': ('SPINTROPY_RUNTIME_TABLE', 'spintropy_runtimes.tsv'),
    'matlab_runtimes.py': ('MATLAB_RUNTIME_TABLE', 'matlab_runtimes.tsv'),
}
# What gpu.tsv keeps of each fragment of a GPU sweep: which attempt it was,
# then what the job saw of the card. gpu_backend and gpu_line are a Python
# side's, and empty for a MATLAB side
GPU_FIELDS = (
    'task',
    'side',
    'example',
    'attempt',
    'job',
    'node',
    'status',
    'gpu_name',
    'gpu_samples',
    'gpu_util_max',
    'gpu_peak_mib',
    'gpu_forced',
    'gpu_backend',
    'gpu_line',
)
# Nodes no array may run on: this site's list, empty for a site with none.
# COSMOS's cn182 has no libatomic.so.1, which MATLAB R2025b's MPI needs to
# start SPMD
EXCLUDE_NODES = ('cn182',)


def now() -> str:
    """The time, to the second, for the records."""
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def number(text: str | None) -> float | None:
    """A table cell as a float, or None for '-', '' and anything else."""
    try:
        return float(text) if text not in (None, '', '-') else None
    except ValueError:
        return None


def read_tsv(path: Path) -> list[dict[str, str]]:
    """The rows of a TSV with a header row, or nothing if it does not exist."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    if not lines:
        return []
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:] if line.strip()]


def append_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    """Append rows to a TSV, writing its header first if it is new."""
    if not rows:
        return
    new = not path.exists()
    # An existing file keeps its own column order
    if not new:
        fields = tuple(path.read_text().split('\n', 1)[0].split('\t'))
    with path.open('a') as handle:
        if new:
            handle.write('\t'.join(fields) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(field, '')).replace('\t', ' ') for field in fields) + '\n')


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    """Run a command from the repository root, capturing its text output."""
    return subprocess.run(command, cwd=PROJDIR, text=True, capture_output=True, **kwargs)


def guards(snippet: str, allowed: str | None = None) -> str:
    """The output of a snippet of bash run with runner_guards.sh sourced.

    A failure whose whole stderr is `allowed` is not one; any other failure
    stops the run.
    """
    result = run(['bash', '-c', f'. scripts/lib/runner_guards.sh >/dev/null && {snippet}'])
    if result.returncode != 0 and result.stderr != allowed:
        raise SystemExit(f'oneoff_sweep: `{snippet}` failed:\n{result.stderr}')
    return result.stdout


def gpu_partition() -> str:
    """The host profile's GPU partition, HOST_SLURM_GPU_PARTITION. A host whose
    profile names none cannot run a GPU sweep."""
    partition = guards('echo "${HOST_SLURM_GPU_PARTITION:-}"').strip()
    if not partition:
        raise SystemExit(
            'oneoff_sweep: the host profile names no GPU partition (HOST_SLURM_GPU_PARTITION); a GPU sweep needs one'
        )
    return partition


def host_account() -> str:
    """The account submit.sh submits under when its command line names none, as
    the host layer finds it: HOST_SLURM_ACCOUNT from the environment, which the
    host file's `${HOST_SLURM_ACCOUNT:-...}` form lets stand, or else what
    scripts/host.conf (or the file GUARDS_HOST_CONF names) sets, read by
    sourcing runner_guards.sh as `guards` does. Empty when neither names one."""
    return os.environ.get('HOST_SLURM_ACCOUNT', '') or guards('echo "${HOST_SLURM_ACCOUNT:-}"').strip()


def require_an_account(named: str | None, resuming: bool) -> None:
    """Refuse to go on when no account would reach submit.sh, which then
    refuses every array and every relay run: none named (with --account, or as
    the ACCOUNT a resumed RUNDIR's oneoff.conf records) and none the host layer
    finds (host_account). `start` calls this before it writes anything or moves
    any capture. A resumed sweep that recorded no ACCOUNT takes no --account
    now, so the message names the one way left for it."""
    if named or host_account():
        return
    if resuming:
        raise SystemExit(
            'oneoff_sweep: no SLURM account to submit this sweep under, so nothing was written. It was started '
            'without --account, so its submissions use HOST_SLURM_ACCOUNT: set it in scripts/host.conf '
            '(scripts/host.conf.example shows the line) or in the environment, and run start again.'
        )
    raise SystemExit(
        'oneoff_sweep: no SLURM account to submit the sweep under, so nothing was written and no capture moved. '
        'Name one with `start --account NAME`, or set HOST_SLURM_ACCOUNT in scripts/host.conf '
        '(scripts/host.conf.example shows the line) or in the environment.'
    )


def slurm_name(option: str, value: str | None) -> str | None:
    """An account or a partition named on the command line, or None when none
    was. It is written between quotes into oneoff.conf, which the job script
    sources, so a name of anything but letters, digits, `_`, `.` and `-` is
    refused."""
    if value is not None and not re.fullmatch('[A-Za-z0-9_.-]+', value):
        raise SystemExit(f'oneoff_sweep: {option} {value!r} is not a name of letters, digits, _ . and -')
    return value


def whole_node_cpus(partition: str) -> int | None:
    """The CPUs of one node of a partition whose nodes are allocated whole
    (OverSubscribe=EXCLUSIVE), where a job is charged its node and not its
    cores; None for a partition that shares its nodes. The largest node counts
    when they differ."""
    result = run(['sinfo', '-h', '-p', partition, '-o', '%c|%h'])
    if result.returncode != 0 or not result.stdout.strip():
        raise SystemExit(f'oneoff_sweep: sinfo could not describe partition {partition}:\n{result.stderr}')
    cpus = []
    for line in result.stdout.splitlines():
        count, _, sharing = line.strip().partition('|')
        if sharing != 'EXCLUSIVE':
            return None
        cpus.append(int(count.rstrip('+')))
    return max(cpus)


def read_conf(rundir: Path) -> dict[str, str]:
    """RUNDIR/oneoff.conf, a file of KEY=value lines that the job script sources."""
    conf = {}
    for line in (rundir / 'oneoff.conf').read_text().splitlines():
        if '=' in line and not line.startswith('#'):
            key, value = line.split('=', 1)
            conf[key] = value.strip("'")
    return conf


def sides_named(choice: str | None) -> tuple[str, ...]:
    """The sides a --sides choice runs, in SIDES' order: the one it names, and
    both for `both` and for no choice. Any other word is refused, as a
    RuntimeError, which a relay run counts as a failure of its own."""
    if choice is None or choice == 'both':
        return SIDES
    if choice not in SIDES:
        raise RuntimeError(f'oneoff_sweep: {choice!r} is not a side: expected one of {SIDES_CHOICES}')
    return (choice,)


def conf_sides(conf: dict[str, str]) -> tuple[str, ...]:
    """The sides the sweep of this oneoff.conf runs: the one its SIDES line
    names, and both for a conf with no such line."""
    return sides_named(conf.get('SIDES'))


def runtime_table(side: str, device: str, output_root: Path) -> Path:
    """The runtime table that the rows of this side of a sweep are built into:
    Validation/'s for a CPU sweep, whatever its output root, and the one under
    its output root for a GPU sweep (write_rows)."""
    root = output_root if device == 'gpu' else PROJDIR / 'Validation'
    return root / TABLE_OF_BUILDER[BUILDER_OF[side]][1]


def shown(path: Path) -> str:
    """A path as printed: from the repository root when it is under it."""
    return str(path.relative_to(PROJDIR)) if path.is_relative_to(PROJDIR) else str(path)


def stage_slug(side: str, tier: str) -> str:
    """The stage directory of this side and tier: its number in STAGES, then both."""
    return f'{STAGES.index((side, tier)) + 1}-{side}-{tier}'


def hms(seconds: int) -> str:
    """Seconds as sbatch's H:MM:SS."""
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'


# ------------------------------------------------------------------ lists ---


def derive_lists(only: set[str], examples_file: Path | None, include_infeasible: bool = False) -> dict[str, list[str]]:
    """The examples of each selected tier, as runner_guards.sh's
    guards_select_tier selects them, less infeasible.txt's, and only those in
    examples_file when one is given. A tier that matches nothing is empty,
    where guards_select_tier by itself refuses it.

    With include_infeasible, an example of infeasible.txt that examples_file
    names is not held out, and is printed; without an examples_file that is
    refused, since it would plan every example no batch can finish.
    """
    if include_infeasible and examples_file is None:
        raise SystemExit(
            'oneoff_sweep: --include-infeasible needs --examples: it runs only the held-out examples that file names'
        )
    held = set(guards('guards_infeasible_keys Validation/corpus/infeasible.txt').split())
    wanted = None
    if examples_file is not None:
        wanted = [line.strip() for line in examples_file.read_text().splitlines() if line.strip()]
    if include_infeasible and wanted is not None:
        included = sorted(held & set(wanted))
        held -= set(included)
        print(f'  held out by infeasible.txt, and run because --examples names them: {included or "none"}')
    lists: dict[str, list[str]] = {}
    out = PROJDIR / 'tmp' / f'oneoff_tier_{os.getpid()}.txt'
    for tier in TIERS:
        # guards_select_tier writes the file only when an example matches, so
        # the previous tier's list would stand in for an empty tier's
        out.unlink(missing_ok=True)
        # It refuses a tier that matches nothing, which is empty here; any
        # other failure stops the sweep
        guards(f'guards_select_tier {tier} {out} >/dev/null', allowed=f'TIER={tier} matched no examples.\n')
        lists[tier] = [line.strip() for line in out.read_text().splitlines() if line.strip()] if out.exists() else []
    out.unlink(missing_ok=True)
    for tier in TIERS:
        members = [example for example in lists[tier] if example not in held]
        if wanted is not None:
            members = [example for example in members if example in wanted]
        lists[tier] = members if tier in only else []
    if wanted is not None:
        listed = {example for members in lists.values() for example in members}
        missing = [example for example in wanted if example not in listed]
        if missing:
            raise SystemExit(f'oneoff_sweep: not in any selected tier, or held out: {missing}')
    return lists


def runtime_rows() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """The Python and MATLAB runtime tables, by example."""
    python = {row['example']: row for row in read_tsv(PROJDIR / 'Validation' / 'spintropy_runtimes.tsv')}
    matlab = {row['example']: row for row in read_tsv(PROJDIR / 'Validation' / 'matlab_runtimes.tsv')}
    return python, matlab


@dataclasses.dataclass
class PlanRow:
    """One example's tier, the size both sides start at, and each side's
    budget and cap in seconds; `sized` when --sizes set them, and its jobs ask
    for the cap itself and not for a band."""

    example: str
    tier: str
    size: int
    budget: dict[str, int]
    caps: dict[str, int]
    sized: bool = False

    def band(self, seconds: int) -> int:
        """The time, before the slack, that a job of this example asks for to
        hold this many seconds."""
        return seconds if self.sized else band_of(seconds)


def plan_rows(lists: dict[str, list[str]]) -> list[PlanRow]:
    """Each example's starting size, and each side's cap and budget, as
    oneoff_sizing.plan_example sizes them from both sides' rows. The tier is
    the one the example was selected in, which names its stages."""
    python, matlab = runtime_rows()
    plan = []
    for tier in TIERS:
        for example in lists[tier]:
            rows = {'python': python.get(example), 'matlab': matlab.get(example)}
            _, caps, size, budget = plan_example(rows)
            plan.append(PlanRow(example, tier, size, budget, caps))
    return plan


def read_sizes(path: Path | None, planned: set[str]) -> dict[str, tuple[int, int]]:
    """{example: (cores, cap in seconds)} from a --sizes file of
    example<TAB>cores<TAB>cap_seconds lines; nothing when no file is named.
    `#` lines, blank lines and a header row (first field `example`) are
    skipped. Every fault is refused, naming the line: fields that are not
    three, a name the plan does not hold or that an earlier line gave, cores
    off the ladder, a cap that is not a positive whole number, and a cap that
    with BAND_SLACK_S exceeds MAX_JOB_TIME_S. So is a file that is missing or
    names no example."""
    if path is None:
        return {}
    if not path.is_file():
        raise SystemExit(f'{path} is missing')
    sizes: dict[str, tuple[int, int]] = {}
    for count, line in enumerate(path.read_text().splitlines(), 1):
        fields = [field.strip() for field in line.split('\t')]
        if not line.strip() or line.lstrip().startswith('#') or fields[0] == 'example':
            continue
        where = f'{path} line {count}'
        if len(fields) != 3:
            raise SystemExit(f'{where}: expected example<TAB>cores<TAB>cap_seconds, read {line!r}')
        example, cores, cap = fields
        if example in sizes:
            raise SystemExit(f'{where}: {example} is named twice')
        if example not in planned:
            raise SystemExit(f'{where}: {example} is not in this plan')
        if not re.fullmatch('[0-9]+', cores) or int(cores) not in LADDER:
            raise SystemExit(f'{where}: {cores!r} cores is not on the ladder {LADDER}')
        if not re.fullmatch('[0-9]+', cap) or int(cap) <= 0:
            raise SystemExit(f'{where}: the cap {cap!r} is not a positive whole number of seconds')
        if int(cap) + BAND_SLACK_S > MAX_JOB_TIME_S:
            raise SystemExit(
                f'{where}: a cap of {cap} s plus {BAND_SLACK_S} s of slack exceeds '
                f'the {MAX_JOB_TIME_S} s a job may ask for'
            )
        sizes[example] = (int(cores), int(cap))
    if not sizes:
        raise SystemExit(f'{path} names no example')
    return sizes


def apply_sizes(plan: list[PlanRow], sizes: dict[str, tuple[int, int]], sides: tuple[str, ...] = SIDES) -> list[str]:
    """Give each example that --sizes names its cores, and both its sides its
    cap as cap and as budget, in place. Returns one line per row overridden,
    saying what the rule had planned: for both sides, or, in a sweep of one
    side, for that side."""
    changed = []
    for row in plan:
        if row.example not in sizes:
            continue
        cores, cap = sizes[row.example]
        # What the rule had planned and what --sizes sets, for the one side a sweep of one side runs, or for both
        if len(sides) == 1:
            changed.append(
                f'{row.example}: {row.size} -> {cores} cores; cap {row.caps[sides[0]]} and budget '
                f'{row.budget[sides[0]]} -> {cap} s for its {sides[0]} side'
            )
        else:
            changed.append(
                f'{row.example}: {row.size} -> {cores} cores; caps {row.caps} and budgets {row.budget} -> '
                f'{cap} s for both sides'
            )
        # The named cores, and the cap as both sides' cap and budget
        row.size = cores
        row.caps = {side: cap for side in SIDES}
        row.budget = {side: cap for side in SIDES}
        row.sized = True
    return changed


def reservation(
    plan: list[PlanRow], node_cpus: int | None = None, sides: tuple[str, ...] = SIDES
) -> tuple[float, float]:
    """Core-hours if every job ran to its time limit: the first wave, and the
    retries at the cap that each TIMEOUT below its side's cap would then owe.
    Each job is charged its own cores, or node_cpus when one is given: a whole
    node, on a partition that allocates its nodes whole. Only the jobs of
    `sides` are counted: both, or the one side a sweep of one side runs."""
    first = retry = 0.0
    for row in plan:
        charged = node_cpus or row.size
        for side, budget in row.budget.items():
            if side not in sides:
                continue
            cap = row.caps[side]
            first += charged * (row.band(budget) + BAND_SLACK_S) / 3600
            if budget < cap:
                retry += charged * (row.band(cap) + BAND_SLACK_S) / 3600
    return first, retry


def standing_sizes(plan: list[PlanRow], side: str, table: Path) -> list[str]:
    """What a sweep of one side prints of the side it does not run: one line
    naming that side's runtime table, whose rows stand, then one line for each
    example of the plan whose size is not the `cores` of its row there, or that
    has no row there. `side` is the side that runs. Nothing is decided by it:
    the size is the plan's, and --sizes sets another."""
    # The standing rows of the side that does not run, by example
    other = other_side(side)
    rows = {row['example']: row for row in read_tsv(table)}
    # Each planned example whose size is not its standing row's cores, or that has no row
    differing = []
    for row in plan:
        standing = rows.get(row.example)
        if standing is None:
            differing.append(f'{row.example}: {side} at {row.size} core(s), and no {other} row')
        elif number(standing.get('cores')) != row.size:
            differing.append(
                f'{row.example}: {side} at {row.size} core(s), its {other} row at {standing.get("cores") or "-"} '
                f'({standing.get("status") or "-"})'
            )
    if not differing:
        return [f'the {other} rows of {shown(table)} stand, each measured at the cores its example is planned at']
    return [
        f'the {other} rows of {shown(table)} stand; {len(differing)} of the {len(plan)} example(s) are planned at '
        f'other cores than that row was measured at, or have none (--sizes sets a size):',
        *differing,
    ]


# ------------------------------------------------------------------ state ---


def job_names(conf: dict[str, str]) -> tuple[str, str]:
    """The job names of the relay and of the tasks of the sweep this
    oneoff.conf describes. A GPU sweep's carry GPU_NAME_SUFFIX, so that a CPU
    sweep and a GPU sweep in the queue together each see their own jobs."""
    suffix = GPU_NAME_SUFFIX if conf.get('DEVICE', 'cpu') == 'gpu' else ''
    # A side run's names end in its tag (THE TAG, in the header)
    if conf.get('TAG'):
        suffix += f'-{conf["TAG"]}'
    return RELAY_NAME + suffix, TASK_NAME + suffix


def sweep_names(device: str, tag: str | None = None) -> str:
    """The comma-separated job names of every sweep that writes this device's
    output root: the one-off sweep's relay and tasks, and the whole-node
    sweep's. With a tag, the names of that side run alone: it has an output
    root of its own, so no other sweep's jobs are its concern."""
    if tag:
        return ','.join(job_names({'DEVICE': device, 'TAG': tag}))
    relay_name, task_name = job_names({'DEVICE': device})
    return f'{relay_name},{task_name},{WHOLE_NODE_NAME[device]}'


def live_tasks(task_name: str = TASK_NAME) -> dict[str, int]:
    """This user's queued and running tasks of that job name, with their CPUs."""
    result = run(['squeue', '-h', '-r', '-u', os.environ.get('USER', ''), '-n', task_name, '-o', '%i %C'])
    if result.returncode != 0:
        raise RuntimeError(f'oneoff_sweep: squeue failed:\n{result.stderr}')
    live = {}
    for line in result.stdout.splitlines():
        task, cpus = line.split()
        live[task] = int(cpus)
    return live


def all_my_jobs() -> int:
    """Every job of this user in the queue, array tasks one by one."""
    result = run(['squeue', '-h', '-r', '-u', os.environ.get('USER', ''), '-o', '%i'])
    return len(result.stdout.splitlines())


def queued(names: str) -> list[str]:
    """This user's jobs of these comma-separated names, pending or running."""
    result = run(['squeue', '-h', '-u', os.environ.get('USER', ''), '-n', names, '-o', '%i'])
    if result.returncode != 0:
        raise SystemExit(f'oneoff_sweep: squeue failed:\n{result.stderr}')
    return result.stdout.split()


def read_fragment(path: Path) -> dict[str, str]:
    """A fragment: its row on line 1, then key=value facts."""
    lines = path.read_text().splitlines()
    facts = dict(line.split('=', 1) for line in lines[1:] if '=' in line)
    facts['row'] = lines[0] if lines else ''
    facts['status'] = facts['row'].split('|', 1)[0]
    return facts


def collect_fragments(rundir: Path) -> list[tuple[Path, dict[str, str]]]:
    """The finished fragments, each read once, with the attempt it records.

    A job that ran while src/ differed from its commit ran code no commit
    holds, so its attempt counts as HARNESS and is run again.
    """
    found = []
    for path in sorted((rundir / 'frag').glob('*/*.row')):
        facts = read_fragment(path)
        attempt = {field: facts.get(field, '') for field in ATTEMPT_FIELDS}
        attempt['resolved'] = facts.get('ended', now())
        if facts.get('src_dirty', '0') not in ('', '0'):
            attempt['status'] = 'HARNESS'
        # The node's CPU model and kernel, which record() keeps in nodes.tsv; a
        # fragment that does not say them reads "-"
        attempt['cpu_model'] = facts.get('cpu_model') or '-'
        attempt['kernel'] = facts.get('kernel') or '-'
        # The pools the run opened and their seconds, which record() keeps in
        # pool.tsv; what a fragment did not say, or said in no number, reads "-"
        opens, seconds = facts.get('pool_opens', ''), facts.get('pool_s', '')
        attempt['pool_opens'] = opens if re.fullmatch(r'[0-9]+', opens) else '-'
        attempt['pool_s'] = seconds if re.fullmatch(r'[0-9]+\.[0-9]+', seconds) else '-'
        # A GPU sweep's job says so, and what it saw of the card: record()
        # keeps those in gpu.tsv, and attempts.tsv takes its own fields only
        if facts.get('device') == 'gpu':
            attempt['device'] = 'gpu'
            attempt.update({field: facts.get(field, '') for field in GPU_FIELDS if field.startswith('gpu_')})
        found.append((path, attempt))
    return found


def find_lost(
    rundir: Path,
    live: dict[str, int],
    fragments: list[tuple[Path, dict[str, str]]],
    judged: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Every submitted task that left no fragment and has left the queue.

    LOST, or CANCELLED when SLURM says it was cancelled: a deliberate stop,
    which is no fault of the example or the harness, and is not a strike. A
    task a person judged after a halt (`judged`, which `start` wrote down) is
    CANCELLED too: its fragment, if it had one, that person deleted, so the
    attempt is discarded, and its example runs again.
    """
    resolved = {row['task'] for row in read_tsv(rundir / 'attempts.tsv')}
    resolved |= {attempt['task'] for _, attempt in fragments}
    lost = [row for row in read_tsv(rundir / 'tasks.tsv') if row['task'] not in resolved and row['task'] not in live]
    if not lost:
        return []
    # A task cancelled before it started has no record of its own: sacct
    # reports it under its array's id alone, and --array gives each task a
    # line of its own. A judged task needs no answer
    asked = [row for row in lost if row['task'] not in judged]
    states = {}
    if asked:
        arrays = sorted({row['task'].split('_')[0] for row in asked})
        result = run(['sacct', '-X', '-n', '-P', '--array', '-o', 'JobID,State', '-j', ','.join(arrays)])
        if result.returncode != 0:
            raise RuntimeError(f'oneoff_sweep: sacct failed:\n{result.stderr}')
        for line in result.stdout.splitlines():
            if '|' in line:
                job, state = line.split('|', 1)
                states[job] = state
    added = []
    for row in lost:
        attempt = {field: row.get(field, '') for field in ATTEMPT_FIELDS}
        if row['task'] in judged:
            attempt['status'] = 'CANCELLED'
            attempt['row'] = 'discarded on resume after a halt'
        else:
            state = states.get(row['task'], 'unknown')
            attempt['status'] = 'CANCELLED' if state.startswith('CANCELLED') else 'LOST'
            attempt['row'] = f'sacct {state}'
        attempt['resolved'] = now()
        added.append(attempt)
    return added


def breaker_trips(attempts: list[dict[str, str]]) -> bool:
    """True when most of one run's new attempts failed, and at least BREAKER_MIN
    of them: a fault of the system rather than of the examples."""
    broken = [attempt for attempt in attempts if attempt['status'] in ('FAIL', 'HARNESS', 'LOST')]
    return len(broken) >= BREAKER_MIN and 2 * len(broken) > len(attempts)


def record(rundir: Path, fragments: list[tuple[Path, dict[str, str]]], lost: list[dict[str, str]]) -> None:
    """Append each new attempt to attempts.tsv once, then remove exactly the
    fragments that were read, never one that arrived since.

    A GPU sweep's fragment also goes to gpu.tsv, once, and first: a run that
    dies between the two files leaves the attempt to be recorded by the next
    run, and its GPU facts already kept. In the same way every fragment's node
    goes to nodes.tsv, and what it said of its pools to pool.tsv.
    """
    # Each new task's pools to pool.tsv: a fragment that names no device is a CPU run, and "-" is what it does not say
    in_pool = {row['task'] for row in read_tsv(rundir / 'pool.tsv')}
    append_tsv(
        rundir / 'pool.tsv',
        POOL_FIELDS,
        [
            {
                **attempt,
                'device': attempt.get('device') or 'cpu',
                'pool_opens': attempt.get('pool_opens') or '-',
                'pool_s': attempt.get('pool_s') or '-',
            }
            for _, attempt in fragments
            if attempt['task'] not in in_pool
        ],
    )
    # Each new task's node, CPU model and kernel to nodes.tsv, "-" for what the fragment does not say
    in_nodes = {row['task'] for row in read_tsv(rundir / 'nodes.tsv')}
    append_tsv(
        rundir / 'nodes.tsv',
        NODE_FIELDS,
        [
            {**attempt, 'cpu_model': attempt.get('cpu_model') or '-', 'kernel': attempt.get('kernel') or '-'}
            for _, attempt in fragments
            if attempt['task'] not in in_nodes
        ],
    )
    # Each new task of a GPU run to gpu.tsv
    on_gpu = {row['task'] for row in read_tsv(rundir / 'gpu.tsv')}
    append_tsv(
        rundir / 'gpu.tsv',
        GPU_FIELDS,
        [attempt for _, attempt in fragments if attempt.get('device') == 'gpu' and attempt['task'] not in on_gpu],
    )
    known = {row['task'] for row in read_tsv(rundir / 'attempts.tsv')}
    new = [attempt for _, attempt in fragments if attempt['task'] not in known]
    new += [attempt for attempt in lost if attempt['task'] not in known]
    append_tsv(rundir / 'attempts.tsv', ATTEMPT_FIELDS, new)
    for path, _ in fragments:
        path.unlink(missing_ok=True)


def side_state(attempts: list[dict[str, str]], size: int, cap: int) -> tuple[str, dict[str, str] | None, int]:
    """(state, final attempt, budget for a retry) of one side at one size,
    under this side's own cap.

    state is `final` (a verdict), `gaveup` (HARNESS or LOST twice, or four
    attempts at this size whatever they said), `retry-cap` (a TIMEOUT below the
    cap, which is retried once at the cap), `retry` (one HARNESS or LOST) or
    `owed`. A CANCELLED attempt counts for nothing. With no attempt at this
    size, a verdict the side reached at a smaller size stands when the example
    moved up and the sizing rule keeps it (`kept_verdict`).
    """
    for attempt in attempts:
        if attempt['status'] == 'NOPAIR':
            return 'final', attempt, 0
    here = [attempt for attempt in attempts if int(attempt['cores']) == size and attempt['status'] != 'CANCELLED']
    harness = [attempt for attempt in here if attempt['status'] in ('HARNESS', 'LOST')]
    if len(harness) >= RETRIES_HARNESS or len(here) >= MAX_ATTEMPTS_PER_SIZE:
        return 'gaveup', None, 0
    for attempt in reversed(here):
        status = attempt['status']
        if status in VERDICTS:
            return 'final', attempt, 0
        if status == 'CAPPED' and capped_is_final(size):
            return 'final', attempt, 0
        if status == 'TIMEOUT':
            if int(attempt['timeout_s']) >= cap:
                return 'final', attempt, 0
            return 'retry-cap', None, cap
    if harness:
        return 'retry', None, int(harness[-1]['timeout_s'])
    kept = kept_verdict(attempts, size, cap) if not here else None
    if kept is not None:
        return 'final', kept, 0
    return 'owed', None, 0


def kept_verdict(attempts: list[dict[str, str]], size: int, cap: int) -> dict[str, str] | None:
    """The verdict a side keeps from a smaller size after another side's
    CAPPED moved the example up to `size`: its last attempt there, when that is
    a FAIL, or a TIMEOUT at its cap, that the rule does not run again
    (oneoff_sizing.reruns_when_moved_up: a TIMEOUT at one core runs again, as
    a PASS and a CAPPED do). None when the side runs again."""
    below = [attempt for attempt in attempts if int(attempt['cores']) < size and attempt['status'] != 'CANCELLED']
    if not below:
        return None
    last = below[-1]
    settled = last['status'] == 'FAIL' or (last['status'] == 'TIMEOUT' and int(last['timeout_s']) >= cap)
    if settled and not reruns_when_moved_up(last['status'], int(last['cores'])):
        return last
    return None


def example_size(start: int, attempts: list[dict[str, str]]) -> int:
    """The size both sides now run at: one rung above every CAPPED below the top."""
    size = start
    for attempt in sorted(attempts, key=lambda row: int(row['cores'])):
        cores = int(attempt['cores'])
        if attempt['status'] == 'CAPPED' and not capped_is_final(cores) and cores >= size:
            size = next_rung(cores)
    return size


def assess(rundir: Path, sides: tuple[str, ...] = SIDES) -> dict[str, object]:
    """What every example of the sweep needs now, from the frozen plan and the
    attempts so far: rows ready to write, tasks owed, and the counts.

    `sides` are the sides the sweep runs (conf_sides). With one side, only that
    side has a state: it alone is owed, its own CAPPED alone moves the example
    up, and the example is done when it has a verdict or is given up."""
    plan = {row['example']: row for row in read_tsv(rundir / 'plan.tsv')}
    attempts = read_tsv(rundir / 'attempts.tsv')
    resolved = {row['task'] for row in attempts}
    in_flight = {(row['example'], row['side']) for row in read_tsv(rundir / 'tasks.tsv') if row['task'] not in resolved}
    written = {tuple(line.split('|', 1)) for line in _lines(rundir / 'written.txt')}
    # The examples --sizes named, whose jobs ask for their cap itself
    sized = {row['example'] for row in read_tsv(rundir / 'sizes.tsv')}
    by_example: dict[str, list[dict[str, str]]] = {}
    for row in attempts:
        by_example.setdefault(row['example'], []).append(row)
    ready, owed, counts = [], [], {'done': 0, 'running': 0, 'owed': 0, 'gaveup': 0}
    for example, entry in plan.items():
        tier = entry['tier']
        # Each side's own cap; a plan with no per-side caps takes its tier's for both
        caps = {side: int(entry.get(f'cap_{side}') or CAPS[tier]) for side in SIDES}
        history = [row for row in by_example.get(example, []) if row['side'] in sides]
        size = example_size(int(entry['size']), history)
        states = {}
        for side in sides:
            states[side] = side_state([row for row in history if row['side'] == side], size, caps[side])
        terminal = all(state in ('final', 'gaveup') for state, _, _ in states.values())
        if terminal:
            counts['done'] += 1
            for side, (state, attempt, _) in states.items():
                if state == 'final' and (example, side) not in written:
                    ready.append({'example': example, 'side': side, 'tier': tier, 'row': attempt['row']})
            counts['gaveup'] += sum(state == 'gaveup' for state, _, _ in states.values())
            continue
        for side, (state, _, retry_budget) in states.items():
            if state in ('final', 'gaveup'):
                continue
            if (example, side) in in_flight:
                counts['running'] += 1
                continue
            counts['owed'] += 1
            budget = retry_budget or int(entry[f'budget_{side}'])
            if size != int(entry['size']):
                budget = caps[side]
            owed.append(
                {
                    'side': side,
                    'example': example,
                    'stage': stage_slug(side, tier),
                    'timeout_s': budget,
                    'band': budget if example in sized else band_of(budget),
                    'cores': size,
                    'attempt': len([row for row in history if row['side'] == side]) + 1,
                    'rank': (int(entry.get('priority') or 0), TIERS.index(tier), example, side),
                }
            )
    owed.sort(key=lambda task: task['rank'])
    return {'ready': ready, 'owed': owed, 'counts': counts}


def _lines(path: Path) -> list[str]:
    """A file's non-empty lines, or nothing if it does not exist."""
    return [line for line in path.read_text().splitlines() if line] if path.exists() else []


def moved_up(rundir: Path, sides: tuple[str, ...]) -> list[str]:
    """One line for each example whose size is now above the one it was
    planned at, after a CAPPED of one of `sides`. A sweep of one side prints
    them: the side it does not run stays at the cores its standing row has."""
    # The attempts of the sides this sweep runs, by example
    by_example: dict[str, list[dict[str, str]]] = {}
    for row in read_tsv(rundir / 'attempts.tsv'):
        if row['side'] in sides:
            by_example.setdefault(row['example'], []).append(row)
    # Each example whose CAPPED attempts moved it above the size it was planned at
    moved = []
    for entry in read_tsv(rundir / 'plan.tsv'):
        planned = int(entry['size'])
        size = example_size(planned, by_example.get(entry['example'], []))
        if size != planned:
            moved.append(f'{entry["example"]}: planned at {planned} core(s), now at {size}')
    return moved


def write_rows(rundir: Path, ready: list[dict[str, str]], tables: bool, table_root: Path | None = None) -> str | None:
    """Append each settled row to its stage's results.txt, then rebuild the
    runtime tables from every stage that changed, and from every stage whose
    rebuild failed before (RUNDIR/unbuilt.txt).

    The builders write Validation/'s two tables, unless table_root names
    another directory, as the relay does for a GPU sweep: each builder is then
    run with the variable that redirects its table (SPINTROPY_RUNTIME_TABLE,
    MATLAB_RUNTIME_TABLE) naming the table of that name under table_root.

    Returns why a rebuild failed, or None. A table left behind its ledger
    would be read as the sweep's result, so the relay halts on it, and the
    stage is rebuilt on the first run after the resume, rows or none.
    """
    # Each settled row into its stage's ledger, and its key into written.txt
    changed: dict[str, str] = {}
    for item in ready:
        stage = stage_slug(item['side'], item['tier'])
        (rundir / stage).mkdir(parents=True, exist_ok=True)
        with (rundir / stage / 'results.txt').open('a') as handle:
            handle.write(item['row'] + '\n')
        with (rundir / 'written.txt').open('a') as handle:
            handle.write(f'{item["example"]}|{item["side"]}\n')
        changed[stage] = item['side']
    if not tables:
        return None
    # Rebuild each changed stage's table, and each one whose rebuild failed before
    unbuilt = rundir / 'unbuilt.txt'
    for line in _lines(unbuilt):
        stage, side = line.split('|', 1)
        changed.setdefault(stage, side)
    failed = []
    for stage, side in sorted(changed.items()):
        builder = BUILDER_OF[side]
        command = ['.venv/bin/python', f'scripts/{builder}', 'build', str(rundir / stage / 'results.txt')]
        if table_root is None:
            result = run(command)
        else:
            variable, table = TABLE_OF_BUILDER[builder]
            table_root.mkdir(parents=True, exist_ok=True)
            result = run(command, env={**os.environ, variable: str(table_root / table)})
        print(f'  {builder} build {stage}: exit {result.returncode}')
        if result.returncode != 0:
            failed.append(
                (
                    f'{stage}|{side}',
                    f'`{" ".join(command)}` exited {result.returncode}:\n'
                    f'{result.stdout[-2000:]}\n{result.stderr[-2000:]}',
                )
            )
    if not failed:
        unbuilt.unlink(missing_ok=True)
        return None
    unbuilt.write_text(''.join(f'{key}\n' for key, _ in failed))
    return '\n'.join(why for _, why in failed)


# ----------------------------------------------------------------- guards ---


def halt(rundir: Path, reason: str) -> None:
    """Write HALTED.txt and stop: cancel the sweep's tasks still waiting to
    start, and queue no further relay. Tasks already running finish.

    halted_at.txt stays after a person removes HALTED.txt, and tells `start`
    that the resume follows a halt (`command_start`)."""
    (rundir / 'HALTED.txt').write_text(
        f'{now()} {reason}\n'
        'The pending tasks were cancelled; running ones finish, and their fragments wait in frag/.\n'
        'Read this and put it right, and delete any fragment in frag/ that the fault wrote. Then remove\n'
        'this file and run start again. start notes the finished tasks you have judged: the next relay\n'
        'run records them without weighing them in the breaker, and discards one whose fragment you\n'
        'deleted, so that its example runs again. Tasks still running are weighed as usual.\n'
    )
    (rundir / 'halted_at.txt').write_text(now() + '\n')
    # A RUNDIR with no oneoff.conf yet is a CPU sweep's, as a conf with no DEVICE line is
    conf = read_conf(rundir) if (rundir / 'oneoff.conf').exists() else {}
    task_name = job_names(conf)[1]
    result = run(['scancel', '-u', os.environ.get('USER', ''), '-n', task_name, '-t', 'PENDING'])
    print(f'HALTED: {reason}\n  pending tasks cancelled (scancel exit {result.returncode})')


def named_repository() -> Path | None:
    """The path the environment variable SPINTROPY_REPO names, resolved, or
    None when it is unset or empty."""
    value = os.environ.get('SPINTROPY_REPO', '')
    return Path(value).resolve() if value else None


def watched_src_refusal(repository: Path | None) -> str | None:
    """Why the src/ the guard would watch cannot stand for the src/ the jobs
    run, or None. The jobs run the code under this harness's src/; the guard
    asks git of the watched repository's src/, the harness's own when
    repository is None, else the named one's. git sees no change behind a
    symbolic link, so a watched src/ that is a link leaves the guard blind; and
    a harness whose src/ does not lead to the named repository's src/ has the
    guard watch code that no job runs."""
    harness_src = PROJDIR / 'src'
    if repository is None:
        if harness_src.is_symlink():
            return (
                f'{harness_src} is a link, to {harness_src.resolve()}, and git asked of {PROJDIR} sees no change '
                'behind it, so the src/ guard would never fire: set SPINTROPY_REPO to the package checkout it '
                'links into'
            )
        return None
    named_src = repository / 'src'
    if named_src.is_symlink():
        return (
            f'SPINTROPY_REPO names {repository}, whose src/ is a link, to {named_src.resolve()}, behind which git '
            'sees no change: set SPINTROPY_REPO to the package checkout it links into'
        )
    if harness_src.resolve() != named_src.resolve():
        return (
            f'SPINTROPY_REPO names {repository}, but {harness_src} leads to {harness_src.resolve()}, not to its '
            f'src/, so the guard would watch code the jobs do not run: link {harness_src} to {named_src}, or set '
            'SPINTROPY_REPO to the checkout it links into'
        )
    return None


def source_repository() -> Path | None:
    """The git repository whose src/ the sweep watches and whose commit it
    records, when SPINTROPY_REPO names one. None when it names none: the
    repository is then the one these scripts sit in.

    A harness that is a repository of its own, with the package a separate
    checkout linked at src/, names that checkout: git asked of the harness's
    repository sees nothing change behind the link, so the check would never
    fire. Refused, before anything is planned or written: with SPINTROPY_REPO
    unset, a harness whose src/ is a link; with it set, a path that is not the
    root of a git repository's work tree, one with no commit or no src/
    directory, one that cannot stand between quotes in oneoff.conf, which the
    job script sources, one whose src/ is a link, and one whose src/ the
    harness's src/ does not lead to (watched_src_refusal).
    """
    repository = named_repository()
    if repository is None:
        # The harness's own src/, which git cannot watch behind a link
        why = watched_src_refusal(None)
        if why:
            raise SystemExit(f'oneoff_sweep: {why}')
        return None
    named = f'oneoff_sweep: SPINTROPY_REPO names {repository}, which'
    if "'" in str(repository) or '\n' in str(repository):
        raise SystemExit(f'{named} cannot be written between quotes into oneoff.conf')
    # The root itself: inside a work tree but below its root, git would watch
    # a src/ of that directory and record a commit of the repository around it
    top = run(['git', '-C', str(repository), 'rev-parse', '--show-toplevel'])
    if top.returncode != 0 or not top.stdout.strip() or Path(top.stdout.strip()).resolve() != repository:
        raise SystemExit(f'{named} is not the root of a git repository: {top.stderr.strip() or top.stdout.strip()}')
    if run(['git', '-C', str(repository), 'rev-parse', '--verify', '--quiet', 'HEAD^{commit}']).returncode != 0:
        raise SystemExit(f'{named} has no commit for the sweep to record')
    if not (repository / 'src').is_dir():
        raise SystemExit(f'{named} has no src/ directory to watch')
    # Its src/ must be no link, and the very src/ that the harness's src/ leads to
    why = watched_src_refusal(repository)
    if why:
        raise SystemExit(f'oneoff_sweep: {why}')
    return repository


def tree_is_safe(rundir: Path, conf: dict[str, str]) -> str | None:
    """None, or why the checkout is no longer the one the sweep started from.

    src/ is read in the repository the conf records as SPINTROPY_REPO, never
    in one this run's environment names, and for a conf that records none in
    the repository these scripts sit in.

    The mirror is read only for a sweep that runs a MATLAB side (conf_sides):
    no job of a sweep of the Python side alone reads it.
    """
    if 'matlab' in conf_sides(conf):
        mirror = run(['git', '--no-optional-locks', '-C', 'Spinach-main-live', 'status', '--porcelain'])
        if mirror.stdout.strip():
            return f'Spinach-main-live is not clean:\n{mirror.stdout}'
        mirror_head = run(['git', '-C', 'Spinach-main-live', 'rev-parse', 'HEAD']).stdout.strip()
        if mirror_head != conf.get('MIRROR_HEAD', mirror_head):
            return f'Spinach-main-live moved from {conf["MIRROR_HEAD"]} to {mirror_head} during the sweep'
    repository = conf.get('SPINTROPY_REPO')
    there = ['-C', repository] if repository else []
    source = run(['git', '--no-optional-locks', *there, 'status', '--porcelain', '--', 'src/'])
    moved = run(['git', *there, 'diff', '--quiet', conf['COMMIT'], 'HEAD', '--', 'src/'])
    if source.stdout.strip() or moved.returncode != 0:
        watched = f'src/ of {repository}' if repository else 'src/'
        return f'{watched} differs from {conf["COMMIT"]}, the commit this sweep started at:\n{source.stdout}'
    return None


# --------------------------------------------------------------- submitting ---


def array_options(
    cores: int,
    band: int,
    tasks: int,
    on_gpu_partition: str | None = None,
    account: str | None = None,
    tag: str | None = None,
) -> list[str]:
    """sbatch's options for one array of this many tasks at this size and band.

    The memory is given a core, which replaces oneoff.sbatch's own
    --mem-per-cpu (a --mem beside it is refused): 5300 MiB, and at the top rung
    what one lu48 node holds. The time is the band plus BAND_SLACK_S.

    A GPU sweep's array names its partition, which submit.sh then leaves as
    given, and one GPU a job, at the same cores, memory and time; it names no
    node to keep off, since EXCLUDE_NODES are lu48 nodes, and its job name is
    the GPU sweep's (job_names). A sweep started with an account names it on
    every array.
    """
    task_name = job_names({'DEVICE': 'cpu' if on_gpu_partition is None else 'gpu', 'TAG': tag or ''})[1]
    options = [
        '--parsable',
        f'--job-name={task_name}',
        f'--cpus-per-task={cores}',
        f'--mem-per-cpu={mb_per_core(cores)}M',
        f'--time={hms(band + BAND_SLACK_S)}',
        f'--array=0-{tasks - 1}',
    ]
    if on_gpu_partition is not None:
        options += [f'--partition={on_gpu_partition}', '--gres=gpu:1']
    elif EXCLUDE_NODES:
        options.append(f'--exclude={",".join(EXCLUDE_NODES)}')
    if account is not None:
        options.append(f'--account={account}')
    return options


def submit_owed(
    rundir: Path, owed: list[dict[str, object]], live: dict[str, int], conf: dict[str, str] | None = None
) -> int:
    """Submit what fits, one array per side, size and band. Returns the tasks.

    conf is the RUNDIR's oneoff.conf, of which three lines count here; with
    none, the sweep is a CPU sweep whose arrays name no account. ACCOUNT names
    the account of every array. With no ACCOUNT, submit.sh names the one it
    finds itself, HOST_SLURM_ACCOUNT from the environment or from
    scripts/host.conf, and refuses every array when neither names one, which
    this run prints as a failed submission. DEVICE='gpu' sends the arrays to the
    partition the conf records as GPU_PARTITION, never to one read again from
    the host profile, and holds the sweep to MAX_GPU_JOBS tasks in flight,
    beside the other limits.
    """
    # The room left under each limit, and a GPU sweep's partition
    conf = conf or {}
    jobs_room = MAX_JOBS - len(live)
    partition = None
    if conf.get('DEVICE', 'cpu') == 'gpu':
        partition = conf.get('GPU_PARTITION')
        if not partition:
            raise RuntimeError(f"oneoff_sweep: {rundir}/oneoff.conf says DEVICE='gpu' and names no GPU_PARTITION")
        jobs_room = min(jobs_room, MAX_GPU_JOBS - len(live))
    cpus_room = MAX_CPUS - sum(live.values())
    submit_room = MAX_SUBMIT - SUBMIT_MARGIN - all_my_jobs()
    # The owed tasks that fit, in the order assess() ranked them, grouped by side, size and band
    chosen: dict[tuple[str, int, int], list[dict[str, object]]] = {}
    for task in owed:
        cores = int(task['cores'])
        if jobs_room <= 0 or submit_room <= 0:
            break
        if cores > cpus_room:
            continue
        # The band the relay gave the task; one that names none takes the
        # shortest that holds its timeout
        band = int(task.get('band') or band_of(int(task['timeout_s'])))
        chosen.setdefault((str(task['side']), cores, band), []).append(task)
        jobs_room -= 1
        submit_room -= 1
        cpus_room -= cores
    # One array per group, its tasks listed in a file the job script reads
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    (rundir / 'arrays').mkdir(exist_ok=True)
    submitted = 0
    for (side, cores, band), tasks in sorted(chosen.items()):
        listing = rundir / 'arrays' / f'{stamp}-{side}-c{cores}-{band}.txt'
        listing.write_text(
            ''.join(
                f'{task["side"]}|{task["example"]}|{task["stage"]}|{task["timeout_s"]}|{task["cores"]}|{task["attempt"]}\n'
                for task in tasks
            )
        )
        result = run(
            [
                'bash',
                'scripts/submit/slurm/submit.sh',
                *array_options(cores, band, len(tasks), partition, conf.get('ACCOUNT'), conf.get('TAG')),
                'scripts/submit/slurm/oneoff.sbatch',
                str(rundir),
                str(listing),
            ]
        )
        array_id = result.stdout.strip().splitlines()[-1].split(';')[0] if result.returncode == 0 else ''
        if not array_id.isdigit():
            print(f'  submission of {listing.name} failed:\n{result.stdout}\n{result.stderr}')
            continue
        append_tsv(
            rundir / 'tasks.tsv',
            TASK_FIELDS,
            [
                {
                    'task': f'{array_id}_{index}',
                    **{
                        field: str(task[field])
                        for field in ('side', 'example', 'stage', 'attempt', 'cores', 'timeout_s')
                    },
                    'submitted': now(),
                }
                for index, task in enumerate(tasks)
            ],
        )
        submitted += len(tasks)
        print(f'  submitted {array_id}: {len(tasks)} {side} task(s), {cores} core(s), band {band // 60} min')
    return submitted


def queue_relay(rundir: Path, begin: str | None) -> str | None:
    """Submit the next relay run, unless one is already waiting. A RUNDIR whose
    oneoff.conf names an ACCOUNT has its relay submitted on that account.

    Returns None when a relay is queued, or one was waiting already, and why
    submit.sh refused the submission when it did: `start` stops on that with a
    failure, and a relay run, which queues its successor twice, only prints it.
    """
    relay_name = job_names(read_conf(rundir))[0]
    pending = run(['squeue', '-h', '-u', os.environ.get('USER', ''), '-n', relay_name, '-t', 'PENDING', '-o', '%i'])
    if pending.stdout.strip():
        print(f'  relay already queued: {pending.stdout.split()}')
        return None
    (PROJDIR / 'tmp' / 'slurm' / 'oneoff').mkdir(parents=True, exist_ok=True)
    options = [
        f'--job-name={relay_name}',
        '--dependency=singleton',
        '--cpus-per-task=1',
        '--time=0:30:00',
        '--output=tmp/slurm/oneoff/relay-%j.out',
    ]
    if begin:
        options.append(f'--begin=now+{begin}')
    account = read_conf(rundir).get('ACCOUNT')
    if account:
        options.append(f'--account={account}')
    result = run(
        [
            'bash',
            'scripts/submit/slurm/submit.sh',
            *options,
            'scripts/submit/slurm/job.sbatch',
            '--',
            '.venv/bin/python',
            'scripts/oneoff_sweep.py',
            'relay',
            str(rundir),
        ]
    )
    if result.returncode != 0:
        print(f'  the relay could NOT be queued (exit {result.returncode}):\n{result.stdout}\n{result.stderr}')
        return f'submit.sh exited {result.returncode}: {(result.stderr or result.stdout).strip()}'
    print(f'  relay queued: {result.stdout.strip().splitlines()[-1]}')
    return None


# ----------------------------------------------------------------- commands ---


def command_plan(args: argparse.Namespace) -> None:
    """Print the sizes, bands and arithmetic of a sweep, writing nothing."""
    if args.gpu_partition is not None and args.device != 'gpu':
        raise SystemExit('oneoff_sweep: --gpu-partition needs --device gpu')
    # A watched src/ that `start` would refuse is refused here too
    repository = source_repository()
    # The sides planned: both, unless --sides names one (a caller that passes
    # no such attribute plans both)
    sides = sides_named(getattr(args, 'sides', None))
    lists = derive_lists(set(args.only.split(',')), args.examples, args.include_infeasible)
    plan = plan_rows(lists)
    overridden = apply_sizes(plan, read_sizes(args.sizes, {row.example for row in plan}), sides)
    print(f'{len(plan)} examples, {len(sides) * len(plan)} side-runs')
    # How many examples start at each size, and side-runs fall in each band and cap
    sizes: dict[int, int] = {}
    bands: dict[tuple[str, int], int] = {}
    caps: dict[tuple[str, int], int] = {}
    for row in plan:
        sizes[row.size] = sizes.get(row.size, 0) + 1
        for side, budget in row.budget.items():
            if side not in sides:
                continue
            band = row.band(budget)
            bands[(side, band)] = bands.get((side, band), 0) + 1
            caps[(side, row.caps[side])] = caps.get((side, row.caps[side]), 0) + 1
    first, retry = reservation(plan, None, sides)
    for tier in TIERS:
        print(f'  {tier:8s}: {len(lists[tier])} examples')
    if len(sides) == 1:
        print(f'  sides   : {sides[0]} only; no {other_side(sides[0])} side is planned, priced or run')
    print('  sizes   : ' + ', '.join(f'{count} at {size}' for size, count in sorted(sizes.items())))
    print(
        '  bands   : ' + ', '.join(f'{side} {band // 60} min: {count}' for (side, band), count in sorted(bands.items()))
    )
    print('  caps    : ' + ', '.join(f'{side} {cap // 60} min: {count}' for (side, cap), count in sorted(caps.items())))
    print(f'  reserved: {first:,.0f} core-hours if every job of the first wave ran to its time limit,')
    print(f'            {first + retry:,.0f} if each TIMEOUT below its cap were then retried at the cap')
    if repository is not None:
        commit = run(['git', '-C', str(repository), 'rev-parse', '--short', 'HEAD']).stdout.strip()
        print(f'  watched : src/ of {repository} (SPINTROPY_REPO), now at commit {commit}')
    if overridden:
        print(f'  by hand : {len(overridden)} example(s) sized by {args.sizes}, each job asking for its cap itself')
        for line in overridden:
            print(f'            {line}')
    if len(sides) == 1:
        # The other side's rows stand in the table this sweep's rows go beside;
        # `plan` takes no output root, so a GPU plan reads the device's own
        table = runtime_table(other_side(sides[0]), args.device, PROJDIR / OUTPUT_ROOT_OF[args.device])
        first_line, *more_lines = standing_sizes(plan, sides[0], table)
        print(f'  standing: {first_line}')
        for line in more_lines:
            print(f'            {line}')
    # A GPU plan's partition, and what it reserves when that partition allocates whole nodes
    if args.device == 'gpu':
        partition = slurm_name('--gpu-partition', args.gpu_partition) or gpu_partition()
        print(f'  device  : gpu, on partition {partition} with --gres=gpu:1, at most {MAX_GPU_JOBS} tasks in flight')
        node_cpus = whole_node_cpus(partition)
        if node_cpus is not None:
            whole_first, whole_retry = reservation(plan, node_cpus, sides)
            print(
                f'            {partition} allocates whole nodes of {node_cpus} CPUs, so each job is charged its node:'
            )
            print(f'            {whole_first:,.0f} core-hours for the first wave at its time limits, and')
            print(f'            {whole_first + whole_retry:,.0f} with each retry at the cap')
    if args.verbose:
        print('    tier     size  caps  budgets  example')
        for row in plan:
            caps_shown = {side: cap for side, cap in row.caps.items() if side in sides}
            budget_shown = {side: budget for side, budget in row.budget.items() if side in sides}
            print(f'    {row.tier:8s} {row.size:3d}  {caps_shown}  {budget_shown}  {row.example}')


def read_priorities(path: Path | None) -> dict[str, int]:
    """Each example's class from a TSV of example and class, with a header, the
    lowest class first in the relay's order, whatever its tier. An example the
    file does not name takes the last class it does."""
    if path is None:
        return {}
    rows = read_tsv(path)
    if not rows:
        raise SystemExit(f'{path} is missing or holds no row')
    return {row['example']: int(row['class']) for row in rows}


def read_force_list(path: Path | None, planned: set[str]) -> list[str]:
    """The examples of a --force-gpu file, one a line, each of which the plan
    must hold; nothing when no file is named. A file that is missing or names
    no example is refused, as one that names an example outside the plan is."""
    if path is None:
        return []
    if not path.is_file():
        raise SystemExit(f'{path} is missing')
    forced = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not forced:
        raise SystemExit(f'{path} names no example')
    unknown = sorted(set(forced) - planned)
    if unknown:
        raise SystemExit(f'{path} names examples this plan does not hold: {unknown[:5]}')
    return forced


def command_start(args: argparse.Namespace) -> None:
    """Initialise a RUNDIR and queue the first relay run, or resume one.

    Refused before anything is written or moved when no account would reach
    submit.sh (require_an_account); stops with a failure when submit.sh refuses
    the relay anyway, since the sweep is then not running."""
    rundir = args.rundir.resolve()
    conf_path = rundir / 'oneoff.conf'
    if (rundir / 'HALTED.txt').exists():
        raise SystemExit(f'{rundir}/HALTED.txt exists: read it, put it right, and remove it first')
    if conf_path.exists():
        # The device is the RUNDIR's, written when it was started: a --device
        # gpu on a CPU sweep's RUNDIR would be ignored, so it is refused
        started_as = read_conf(rundir)
        recorded = started_as.get('DEVICE', 'cpu')
        if args.device == 'gpu' and recorded != 'gpu':
            raise SystemExit(
                f'oneoff_sweep: {rundir} is a {recorded} sweep (oneoff.conf); a GPU sweep is a RUNDIR of its own'
            )
        # So are its account and its GPU partition: one named now that is not
        # the one recorded would be ignored, so it is refused too
        for option, key, named in (
            ('--account', 'ACCOUNT', args.account),
            ('--gpu-partition', 'GPU_PARTITION', args.gpu_partition),
        ):
            if named is not None and named != started_as.get(key):
                raise SystemExit(
                    f'oneoff_sweep: {rundir} was started with {key}={started_as.get(key, "none")!r} (oneoff.conf), '
                    f'not {option} {named}'
                )
        # And so is the repository whose src/ it watches: the relay and the
        # jobs read the one recorded, so a SPINTROPY_REPO that names another
        # now would be ignored, and is refused
        repository_now = named_repository()
        if repository_now is not None and str(repository_now) != started_as.get('SPINTROPY_REPO'):
            raise SystemExit(
                f'oneoff_sweep: {rundir} was started with SPINTROPY_REPO='
                f'{started_as.get("SPINTROPY_REPO", "none")!r} (oneoff.conf), not {repository_now}'
            )
        # And so are its sides: the relay runs the ones recorded, so a --sides
        # that names another choice now would be ignored, and is refused
        sides_recorded = conf_sides(started_as)
        sides_now = getattr(args, 'sides', None)
        if sides_now is not None and sides_named(sides_now) != sides_recorded:
            raise SystemExit(
                f'oneoff_sweep: {rundir} was started as a sweep of '
                f'{"both sides" if len(sides_recorded) > 1 else f"the {sides_recorded[0]} side alone"} '
                f'(oneoff.conf), not --sides {sides_now}'
            )
        # A chain that has stopped, after a stop, a halt or a silent end. A
        # queued relay is this sweep running, and any other job of a sweep on
        # this device is another sweep, a whole-node one's included; only this
        # sweep's own tasks, still running after a halt, may stay
        ours = {row['task'].split('_')[0] for row in read_tsv(rundir / 'tasks.tsv')}
        others = [job for job in queued(sweep_names(recorded, started_as.get('TAG'))) if job.split('_')[0] not in ours]
        if others:
            raise SystemExit(
                f'oneoff_sweep: a {recorded} sweep of this user is in the queue ({", ".join(others)}); '
                'one sweep runs at a time on a device'
            )
        # The relay goes on the recorded account, or on the one submit.sh
        # finds; with neither it would be refused, so nothing is written
        require_an_account(started_as.get('ACCOUNT'), resuming=True)
        # After a halt, the finished tasks with no record are what the person
        # has judged: the next relay run records them without weighing them,
        # and discards one whose fragment that person deleted
        halted_at = rundir / 'halted_at.txt'
        if halted_at.exists():
            still_queued = set(live_tasks(job_names(started_as)[1]))
            unfinished = {row['task'] for row in read_tsv(rundir / 'attempts.tsv')} | still_queued
            judged = [row['task'] for row in read_tsv(rundir / 'tasks.tsv') if row['task'] not in unfinished]
            (rundir / 'resumed.txt').write_text(''.join(f'{task}\n' for task in judged))
            halted_at.unlink(missing_ok=True)
            print(f'{rundir}: resuming after a halt; {len(judged)} finished task(s) judged')
        if len(sides_recorded) == 1:
            print(
                f'{rundir} is already a {recorded} sweep of the {sides_recorded[0]} side alone (oneoff.conf); '
                'queueing its relay'
            )
        else:
            print(f'{rundir} is already a {recorded} sweep (oneoff.conf); queueing its relay')
        # A relay refused leaves the sweep not running: say so, and fail
        refused = queue_relay(rundir, None)
        if refused:
            raise SystemExit(
                f'oneoff_sweep: the relay of {rundir} could not be queued, so the sweep is not running '
                f'({refused}). Put that right and run start again.'
            )
        return
    # A CPU sweep writes into Validation/, and a GPU sweep into ValidationGPU/,
    # unless --output-root names another place
    output_root = (args.output_root or PROJDIR / OUTPUT_ROOT_OF[args.device]).resolve()
    # A side run (--tag) may start beside any sweep, so it must be unable to
    # disturb one: an output root no untagged sweep writes or moves aside, and
    # no runtime tables, which two relays would otherwise rebuild at once
    if args.tag is not None:
        if not re.fullmatch(r'[a-z0-9]{1,16}', args.tag) or args.tag == GPU_NAME_SUFFIX.lstrip('-'):
            raise SystemExit(
                f'oneoff_sweep: --tag {args.tag!r} is not 1 to 16 lower-case letters and digits, or is the GPU suffix'
            )
        default_roots = {(PROJDIR / name).resolve() for name in OUTPUT_ROOT_OF.values()}
        if args.output_root is None or output_root in default_roots:
            raise SystemExit(
                'oneoff_sweep: --tag needs an --output-root that is neither Validation/ nor ValidationGPU/'
            )
        if not args.no_tables:
            raise SystemExit('oneoff_sweep: --tag needs --no-tables: a side run builds no runtime tables')
    # The sides the sweep runs: both, unless --sides names one (a caller that
    # passes no such attribute starts both)
    sides = sides_named(getattr(args, 'sides', None))
    # The old captures, figures and terminal output move aside, both sides' at
    # once, for a sweep that writes Validation/ or is a GPU sweep, unless it
    # keeps them or is a side run. A sweep of one side would write only its
    # own again, so there it is refused, before anything is written or moved
    its_captures = args.device == 'gpu' or output_root == (PROJDIR / 'Validation').resolve()
    moves_aside = its_captures and not args.keep_captures and args.tag is None
    if len(sides) == 1 and moves_aside:
        raise SystemExit(
            f'oneoff_sweep: --sides {sides[0]} needs --keep-captures here: without it start moves the captures, '
            f'figures and terminal output of BOTH sides in {output_root} aside, and this sweep would write only the '
            f"{sides[0]} side's again. Nothing was written or moved."
        )
    if len(sides) == 1 and sides[0] != 'python' and args.force_gpu is not None:
        raise SystemExit(
            f'oneoff_sweep: --force-gpu names examples whose Python side forces the GPU, and --sides {sides[0]} '
            'runs no Python side'
        )
    # One untagged sweep at a time on a device: a second start would move aside the captures a running one writes,
    # a whole-node sweep's included, and the check reads this user's job names, not one RUNDIR. A side run is checked
    # against its own tag's names alone, and a CPU sweep and a GPU sweep have names and output roots of their own
    if queued(sweep_names(args.device, args.tag)):
        raise SystemExit(
            f'oneoff_sweep: a {args.device} sweep of this user is in the queue; stop it before starting another'
        )
    if args.force_gpu is not None and args.device != 'gpu':
        raise SystemExit('oneoff_sweep: --force-gpu needs --device gpu')
    if args.gpu_partition is not None and args.device != 'gpu':
        raise SystemExit('oneoff_sweep: --gpu-partition needs --device gpu')
    account = slurm_name('--account', args.account)
    # Every array and relay run goes on this account, or on the one submit.sh
    # finds; with neither, submit.sh would refuse them all, so the sweep is
    # refused before anything is selected, written or moved
    require_an_account(account, resuming=False)
    # The repository whose src/ the sweep watches, when SPINTROPY_REPO names
    # one: checked before anything is selected or written
    repository = source_repository()
    if args.device == 'gpu':
        # A GPU sweep never writes, or moves aside, the CPU sweep's captures
        if output_root == (PROJDIR / 'Validation').resolve():
            raise SystemExit(
                'oneoff_sweep: a GPU sweep does not write into Validation/, which holds the CPU captures; '
                'name another --output-root'
            )
        # The partition named, or the host profile's as it reads now; the conf
        # records it, and every array of the sweep goes there
        partition = slurm_name('--gpu-partition', args.gpu_partition) or gpu_partition()
    # The plan, and the --sizes, --force-gpu and --priority files read against it
    lists = derive_lists(set(args.only.split(',')), args.examples, args.include_infeasible)
    plan = plan_rows(lists)
    sizes = read_sizes(args.sizes, {row.example for row in plan})
    for line in apply_sizes(plan, sizes, sides):
        print(f'  sized by {args.sizes}: {line}')
    forced = read_force_list(args.force_gpu, {row.example for row in plan})
    priorities = read_priorities(args.priority)
    unknown = sorted(set(priorities) - {row.example for row in plan})
    if unknown:
        raise SystemExit(f'{args.priority} names examples this plan does not hold: {unknown[:5]}')
    if not plan:
        raise SystemExit('oneoff_sweep: nothing selected')
    # The commit the sweep records, whose src/ it then watches: that of the
    # repository these scripts sit in, or of the one SPINTROPY_REPO names, and
    # then this repository's own is recorded beside it
    harness_commit = run(['git', 'rev-parse', '--short', 'HEAD']).stdout.strip()
    commit = harness_commit
    if repository is not None:
        commit = run(['git', '-C', str(repository), 'rev-parse', '--short', 'HEAD']).stdout.strip()
    mirror_head = run(['git', '-C', 'Spinach-main-live', 'rev-parse', 'HEAD']).stdout.strip()
    rundir.mkdir(parents=True, exist_ok=True)
    # A start that stopped part-way left a plan, and perhaps the copies of a
    # --sizes file and a force list; this one replaces them, or has none
    for name in ('plan.tsv', 'sizes.tsv', 'force_gpu.txt'):
        (rundir / name).unlink(missing_ok=True)
    (rundir / 'lists').mkdir(exist_ok=True)
    for tier in TIERS:
        (rundir / 'lists' / f'{tier}.txt').write_text(''.join(f'{example}\n' for example in lists[tier]))
    append_tsv(
        rundir / 'plan.tsv',
        ('example', 'tier', 'size', 'budget_python', 'budget_matlab', 'cap_python', 'cap_matlab', 'priority'),
        [
            {
                'example': row.example,
                'tier': row.tier,
                'size': str(row.size),
                'budget_python': str(row.budget['python']),
                'budget_matlab': str(row.budget['matlab']),
                'cap_python': str(row.caps['python']),
                'cap_matlab': str(row.caps['matlab']),
                'priority': str(priorities.get(row.example, max(priorities.values(), default=0))),
            }
            for row in plan
        ],
    )
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    template = PROJDIR / 'tmp' / 'oneoff' / f'{rundir.name}-{stamp}' / 'template'
    # The comparison must see this sweep's captures, figures and terminal output
    # only, so the old ones, and the composites made from the old figures, are
    # renamed aside, never deleted: a CPU sweep's in Validation/, and a GPU
    # sweep's in its output root
    if moves_aside:
        for name in (
            'python-data',
            'matlab-data',
            'python-plots',
            'matlab-plots',
            'python-text',
            'matlab-text',
            'figureComparison',
        ):
            old = output_root / name
            if old.exists() and any(old.iterdir()):
                old.rename(output_root / f'{name}.superseded-{stamp}')
                print(f'  moved {name} aside, to {name}.superseded-{stamp}')
    # The lines a conf has only for a sweep that uses them: account and tag; the --sizes file, its rows copied to the
    # RUNDIR; that it is a GPU sweep, its partition and force list (the RUNDIR's copy, which the jobs read, and its
    # source); the repository SPINTROPY_REPO named, with the commit of the one these scripts sit in; and its one side
    new_lines = ''
    if account is not None:
        new_lines += f"ACCOUNT='{account}'\n"
    if args.tag is not None:
        new_lines += f"TAG='{args.tag}'\n"
    if sizes:
        append_tsv(
            rundir / 'sizes.tsv',
            SIZE_FIELDS,
            [
                {'example': example, 'cores': str(cores), 'cap_seconds': str(cap)}
                for example, (cores, cap) in sizes.items()
            ],
        )
        new_lines += f"SIZES_SOURCE='{args.sizes.resolve()}'\n"
    if args.device == 'gpu':
        new_lines += f"DEVICE='gpu'\nGPU_PARTITION='{partition}'\n"
        if forced:
            force_copy = rundir / 'force_gpu.txt'
            force_copy.write_text(''.join(f'{example}\n' for example in forced))
            new_lines += f"FORCE_GPU_LIST='{force_copy}'\nFORCE_GPU_SOURCE='{args.force_gpu.resolve()}'\n"
    if repository is not None:
        new_lines += f"SPINTROPY_REPO='{repository}'\nHARNESS_COMMIT='{harness_commit}'\n"
    if len(sides) == 1:
        new_lines += f"SIDES='{sides[0]}'\n"
    conf_path.write_text(
        '# The one-off sweep of this RUNDIR, written by scripts/oneoff_sweep.py start\n'
        f"CREATED='{now()}'\n"
        f"COMMIT='{commit}'\n"
        f"MIRROR_HEAD='{mirror_head}'\n"
        f"OUTPUT_ROOT='{output_root}'\n"
        f"TEMPLATE='{template}'\n"
        f"TABLES='{0 if args.no_tables else 1}'\n" + new_lines
    )
    print(f'{rundir}: {len(plan)} examples at commit {commit}; output to {output_root}')
    if repository is not None:
        print(
            f'  watched: src/ of {repository} (SPINTROPY_REPO), whose commit that is; '
            f'these scripts are at commit {harness_commit}'
        )
    if account is not None:
        print(f'  account {account}: named on every array and every relay run of this sweep')
    if args.device == 'gpu':
        print(
            f'  device gpu: arrays on partition {partition} with --gres=gpu:1, at most {MAX_GPU_JOBS} tasks in '
            f'flight; SPINTROPY_FORCE_GPU=1 for the Python side of {len(forced)} example(s)'
        )
    if len(sides) == 1:
        print(
            f'  sides {sides[0]}: only the {sides[0]} side of each example runs; nothing of the '
            f'{other_side(sides[0])} side is moved, rewritten or run'
        )
        for line in standing_sizes(plan, sides[0], runtime_table(other_side(sides[0]), args.device, output_root)):
            print(f'    {line}')
    # A RUNDIR whose relay was refused is written and not running: say so, and fail
    refused = queue_relay(rundir, None)
    if refused:
        raise SystemExit(
            f'oneoff_sweep: {rundir} is written, but its relay could not be queued, so the sweep is not running '
            f'({refused}). Put that right and run start again, which resumes the RUNDIR.'
        )


def command_relay(args: argparse.Namespace) -> None:
    """One relay run: queue the next run, then merge, decide and submit.

    The next run is queued FIRST, so that a run that fails or is killed cannot
    end the chain; singleton holds it until this one has ended. A run that
    fails is counted, and RELAY_FAILURES_TO_HALT failures in a row halt the
    sweep. A halt or a finished sweep cancels the queued run again.
    """
    rundir = args.rundir.resolve()
    conf = read_conf(rundir)
    print(f'relay at {now()} for {rundir}')
    if (rundir / 'HALTED.txt').exists():
        print('HALTED.txt exists; doing nothing until a person removes it')
        return
    queue_relay(rundir, RELAY_EVERY)
    failures = rundir / 'relay_failures.txt'
    try:
        finished = relay_once(rundir, conf)
    except Exception:
        count = int(failures.read_text()) + 1 if failures.exists() else 1
        failures.write_text(f'{count}\n')
        trace = traceback.format_exc()
        print(f'  this run failed ({count} in a row):\n{trace}')
        if count >= RELAY_FAILURES_TO_HALT:
            halt(rundir, f'{count} relay runs in a row failed; the last:\n{trace}')
        finished = False
    else:
        failures.unlink(missing_ok=True)
    if finished or (rundir / 'HALTED.txt').exists():
        result = run(['scancel', '-u', os.environ.get('USER', ''), '-n', job_names(conf)[0], '-t', 'PENDING'])
        print(f'  the relay chain ends here (scancel exit {result.returncode})')
    else:
        # A no-op when the first call queued one; a second try when it failed
        queue_relay(rundir, RELAY_EVERY)


def relay_once(rundir: Path, conf: dict[str, str]) -> bool:
    """Merge, decide and submit once. True when the sweep is finished."""
    # The sides this sweep runs: both, or the one its conf names, which is said
    sides = conf_sides(conf)
    if len(sides) == 1:
        print(f'  sides: {sides[0]} only (oneoff.conf)')
    # The checkout first: what finished while it differed from the sweep's
    # stays in frag/, unrecorded, for a person to judge, and the template is
    # never staged from a mirror that differs
    why = tree_is_safe(rundir, conf)
    if why:
        halt(rundir, why)
        return False
    # The marker sits BESIDE the template: workdir() links every top-level entry
    # of a template into each working root, so a file inside it breaks them all.
    # The template is the MATLAB side's, and a sweep that runs none stages none
    template = Path(conf['TEMPLATE'])
    marker = template.parent / 'template.complete'
    if 'matlab' in sides and not marker.exists():
        print(f'  staging the template at {template}')
        result = run(['.venv/bin/python', 'scripts/instrument_examples.py', 'stage', str(template)])
        if result.returncode != 0:
            halt(rundir, f'the template could not be staged:\n{result.stdout}\n{result.stderr}')
            return False
        marker.write_text(now() + '\n')
    # The tasks a person judged after a halt, which start wrote down
    judged = frozenset(_lines(rundir / 'resumed.txt'))
    # The queue, then the fragments: a task gone from the queue has already
    # written whatever fragment it will write
    live = live_tasks(job_names(conf)[1])
    fragments = collect_fragments(rundir)
    lost = find_lost(rundir, live, fragments, judged)
    print(f'  {len(fragments)} fragment(s), {len(lost)} task(s) lost or cancelled; {len(live)} task(s) in the queue')
    # The breaker reads this run's new attempts BEFORE any is recorded, so that
    # a fault of the system writes no final row: its fragments stay in frag/.
    # It does not weigh again what a person judged after a halt
    weighed = [attempt for attempt in [attempt for _, attempt in fragments] + lost if attempt['task'] not in judged]
    if breaker_trips(weighed):
        broken = sum(attempt['status'] in ('FAIL', 'HARNESS', 'LOST') for attempt in weighed)
        halt(rundir, f'{broken} of the {len(weighed)} new attempts failed: a fault of the system, not of the examples?')
        return False
    record(rundir, fragments, lost)
    (rundir / 'resumed.txt').unlink(missing_ok=True)
    state = assess(rundir, sides)
    # Validation/'s runtime tables are the CPU sweep's: a GPU sweep builds its
    # own, under its output root
    device = conf.get('DEVICE', 'cpu')
    table_root = Path(conf['OUTPUT_ROOT']) if device == 'gpu' else None
    unbuilt = write_rows(rundir, state['ready'], conf.get('TABLES', '1') == '1', table_root)
    if unbuilt:
        halt(rundir, f'a runtime table could not be rebuilt from its stage ledger, and would lag it:\n{unbuilt}')
        return False
    submitted = submit_owed(rundir, state['owed'], live, conf)
    counts = state['counts']
    summary = (
        f'{now()}: {counts["done"]} examples done ({counts["gaveup"]} side(s) given up), '
        f'{counts["running"] + submitted} side-run(s) queued or running, {counts["owed"] - submitted} owed'
    )
    (rundir / 'STATUS.txt').write_text(summary + '\n')
    print('  ' + summary)
    # In a sweep of one side a CAPPED moves that side up alone: say which
    # examples now run above the cores their other side's standing row has
    if len(sides) == 1:
        for line in moved_up(rundir, sides):
            print(f'  moved up alone: {line}')
    if counts['running'] + counts['owed'] + len(live) > 0:
        return False
    print('  nothing owed and nothing running: the sweep is complete')
    return True


def command_status(args: argparse.Namespace) -> None:
    """A summary of the sweep, from its files and the queue; changes nothing."""
    rundir = args.rundir.resolve()
    if (rundir / 'HALTED.txt').exists():
        print('HALTED:\n' + (rundir / 'HALTED.txt').read_text())
    if (rundir / 'STATUS.txt').exists():
        print('last relay: ' + (rundir / 'STATUS.txt').read_text().strip())
    attempts = read_tsv(rundir / 'attempts.tsv')
    tally: dict[str, int] = {}
    for row in attempts:
        tally[f'{row["side"]} {row["status"]}'] = tally.get(f'{row["side"]} {row["status"]}', 0) + 1
    print('attempts: ' + (', '.join(f'{key} {count}' for key, count in sorted(tally.items())) or 'none yet'))
    for stage in sorted(path.parent.name for path in rundir.glob('*/results.txt')):
        rows = _lines(rundir / stage / 'results.txt')
        verdicts: dict[str, int] = {}
        for row in rows:
            verdicts[row.split('|', 1)[0]] = verdicts.get(row.split('|', 1)[0], 0) + 1
        print(f'  {stage}: ' + ', '.join(f'{key} {count}' for key, count in sorted(verdicts.items())))
    conf = read_conf(rundir)
    # A sweep of one side says so, and which examples a CAPPED moved up alone
    sides = conf_sides(conf)
    if len(sides) == 1:
        print(f'sides: {sides[0]} only (oneoff.conf); the {other_side(sides[0])} side is not run')
        for line in moved_up(rundir, sides):
            print(f'  moved up alone: {line}')
    relay_name, task_name = job_names(conf)
    live = live_tasks(task_name)
    print(f'queue: {len(live)} task(s), {sum(live.values())} CPU(s)')
    relay = run(['squeue', '-h', '-u', os.environ.get('USER', ''), '-n', relay_name, '-o', '%i %T %S'])
    print('relay: ' + (relay.stdout.strip() or 'none queued'))


def command_stop(args: argparse.Namespace) -> None:
    """Cancel the relay chain, and with --arrays every task still queued."""
    user = os.environ.get('USER', '')
    relay_name, task_name = job_names(read_conf(args.rundir.resolve()))
    names = [relay_name] + ([task_name] if args.arrays else [])
    for name in names:
        result = run(['scancel', '-u', user, '-n', name])
        print(f'scancel -n {name}: exit {result.returncode} {result.stderr.strip()}')


def main() -> None:
    """Parse the command line and run the command it names."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'start'):
        command = sub.add_parser(name)
        if name == 'start':
            command.add_argument('rundir', type=Path)
            command.add_argument('--output-root', type=Path)
            command.add_argument('--no-tables', action='store_true')
            command.add_argument('--keep-captures', action='store_true')
            command.add_argument('--priority', type=Path)
            command.add_argument('--force-gpu', type=Path)
            command.add_argument('--account')
            command.add_argument('--tag')
        else:
            command.add_argument('--verbose', action='store_true')
        command.add_argument('--only', default=','.join(TIERS))
        command.add_argument('--examples', type=Path)
        command.add_argument('--include-infeasible', action='store_true')
        command.add_argument('--sizes', type=Path)
        command.add_argument('--device', choices=DEVICES, default='cpu')
        command.add_argument('--gpu-partition')
        # No default: a resume tells a --sides that was named from none
        command.add_argument('--sides', choices=SIDES_CHOICES)
    for name in ('relay', 'status', 'stop'):
        command = sub.add_parser(name)
        command.add_argument('rundir', type=Path)
        if name == 'stop':
            command.add_argument('--arrays', action='store_true')
    args = parser.parse_args()
    {
        'plan': command_plan,
        'start': command_start,
        'relay': command_relay,
        'status': command_status,
        'stop': command_stop,
    }[args.command](args)


if __name__ == '__main__':
    main()
