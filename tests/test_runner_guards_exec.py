"""guards_exec under srun reads an OOM kill from the stats file, and guards_ncores never exceeds the CPU mask.

THE FAILURE THIS PINS. The kernel's OOM kill of a process in an example's
step makes srun exit 1, whatever the step's payload returned: slurmstepd sees
the kill in the step's cgroup and records the step OUT_OF_MEMORY, 0:125 in
sacct. A guards_exec that returned that 1 would have guards_status read it as
FAIL. Then oneoff.sbatch's capture gate, which holds back the captures of a
run that ended on 124 or 137 only, would let an OOM-killed run's captures
through, and the sweep's sizing would never move such a side up a rung.

WHAT IS PINNED, against a private copy of the scripts taken from
SCRIPTS_UNDER_TEST (the repository by default; a run against old code or a
mutant points it at a copy of that):

* guards_exec's srun branch, with a stub srun first on PATH that writes the
  stats line a test chooses where scope_exec.sh would leave its own, and exits
  with the status the test chooses. An OOM kill (field 4 above 0) reads 137
  when the job reached a memory limit of its own while the example ran (field
  5 above 0) or when the job holds its whole node; otherwise srun's status
  stands, as it does with no kill and with no stats file.
* The whole-node test takes the job's CPUs on the node from
  SLURM_JOB_CPUS_PER_NODE and the node's from `nproc --all`. Against the real
  `nproc --all`, whose count the test reads independently through sysconf, a
  "part node" case gives the job one CPU fewer than the node, which a test
  against the CPU mask reads as a whole node. Against a stub nproc that reports
  a node of 96 CPUs for `--all` alone, a job of 48 is a part node, which a test
  against a fixed 48 reads as a whole one.
* GUARDS_RUN_CAPPED_EXTRA reaches run_capped.py after its own options and
  before the command, word for word, in the srun branch only.
* scope_exec.sh writes the job's limit events while its command ran as the
  stats file's fifth field: a count inside a SLURM job's cgroup, "-" outside
  one.
* guards_status books 75, run_capped.py's NO_VERDICT exit from its watchdogs,
  as HARNESS, so that the one-off sweep runs the example again rather than
  recording a FAIL it never reached; 74 and 76 stay FAIL.
* guards_ncores is the smaller of the CPU mask's size and nproc, so an
  OMP_NUM_THREADS above the mask does not size a run above the CPUs it owns
  (GNU nproc prints OMP_NUM_THREADS whenever that is set, even above the
  mask's size). The mask's size is read here through
  sched_getaffinity, not through the code under test.

Every child runs with HOST_PROFILE=none, no host.conf, and no SLURM, GUARDS or
OpenMP variable inherited from the shell that runs pytest: a test that needs
one sets it. The private copy holds runner_guards.sh, host_profile.sh and
scope_exec.sh and no other script, so every function tested here works from
that library alone.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from _paths import ROOT

#: Where the scripts under test come from: the repository, or a copy of old code or a mutant.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

#: The settings runner_guards.sh, host_profile.sh, a host's configuration or a
#: script that builds on them may read from the environment, besides the
#: GUARDS_* and SLURM_* names, which are all withheld. None may leak in from the
#: shell that runs pytest; a test that needs one sets it.
_INHERITED_KNOBS = (
    'SPINTROPY_JOB_SCRIPT',
    'HOST_SCHEDULER',
    'IDLE_NOT_FREE_GB',
    'PYTHONPATH',
    'HOST_PROFILE',
    'HOST_LABEL',
    'TOTAL_GB',
    'NCORES',
    'MEM_FRACTION',
    'WATCHDOG_FLOOR_GB',
    'RESERVE_CORES',
    'ABORT_FILE',
    'OMP_NUM_THREADS',
    'OMP_THREAD_LIMIT',
    'SCOPE_STATS_FILE',
)

#: A stand-in for srun, and for run_capped.py's interpreter in the plain branch:
#: it records its arguments one per line, leaves the stats line the test chose
#: where scope_exec.sh would leave its own, and exits with the status the test
#: chose.
STUB = r"""#!/bin/bash
printf '%s\n' "$@" > "$STUB_ARGUMENTS_FILE"
if [ -n "${STUB_STATS_LINE:-}" ]; then
    printf '%s\n' "$STUB_STATS_LINE" > "$SCOPE_STATS_FILE"
fi
exit "${STUB_STATUS:-0}"
"""

#: A stand-in for nproc that reports the node size a test chose for `--all`
#: alone, and passes every other call to the real nproc, so that the node's
#: size is the only reading a test replaces.
NPROC_STUB = r"""#!/bin/bash
if [ "$*" = "--all" ]; then
    echo "$STUB_NODE_CPUS"
    exit 0
fi
exec "$STUB_REAL_NPROC" "$@"
"""

#: The node size the stub nproc reports: not 48, the size of a COSMOS lu48 node.
STUB_NODE_CPUS = 96

#: The real guards_exec on a stub command. HARNESS_EXTRA is the extra options,
#: '|'-separated, set after sourcing as a caller sets them; in the plain branch
#: run_capped.py's interpreter is the stub.
HARNESS = r"""
. "$GUARDS_TEST_LIB/runner_guards.sh" || exit 90
GUARDS_BACKEND="$HARNESS_BACKEND"
if [ -n "${HARNESS_EXTRA:-}" ]; then
    IFS='|' read -r -a GUARDS_RUN_CAPPED_EXTRA <<< "$HARNESS_EXTRA"
fi
if [ "$GUARDS_BACKEND" = "plain" ]; then
    GUARDS_PYTHON="$HARNESS_STUB"
fi
guards_exec "$HARNESS_OUT/stats" "$HARNESS_OUT/rss" 1 60 "" -- true
printf '%s\n' "$?" > "$HARNESS_OUT/status"
"""

#: guards_ncores, as a runner reads it after sourcing the library.
NCORES_HARNESS = r"""
. "$GUARDS_TEST_LIB/runner_guards.sh" || exit 90
guards_ncores
"""

#: Fields 1 to 3 of a stats line: peak kB, peak tasks and CPU microseconds.
STATS_HEAD = '1048576 3 5000000'

#: Two words for GUARDS_RUN_CAPPED_EXTRA, the second with spaces, which must stay one word.
EXTRA_WORDS = ('--first-extra', 'a value with spaces')

#: (case, the stats line or None for no file, srun's status, the job's shape
#: as _job_cpus reads it, the status guards_exec returns)
VERDICTS = (
    ('an OOM kill after a limit event of the job is CAPPED', f'{STATS_HEAD} 1 2', 1, 'part', 137),
    ('an OOM kill in a job holding its whole node is CAPPED', f'{STATS_HEAD} 1 0', 1, 'whole', 137),
    ('a whole node is read from the first count of a multi-node job', f'{STATS_HEAD} 1 0', 1, 'whole_two', 137),
    ('an OOM kill with no limit event in a shared node stays FAIL', f'{STATS_HEAD} 1 0', 1, 'part', 1),
    ('an OOM kill with no limit event outside a job stays FAIL', f'{STATS_HEAD} 1 0', 1, 'none', 1),
    ('an OOM kill with no job count on a whole node is CAPPED', f'{STATS_HEAD} 1 -', 1, 'whole', 137),
    ('an OOM kill with no job count in a shared node stays FAIL', f'{STATS_HEAD} 1 -', 1, 'part', 1),
    ('no OOM kill leaves srun status though both arms hold', f'{STATS_HEAD} 0 2', 1, 'whole', 1),
    ('no stats file leaves srun status', None, 1, 'whole', 1),
    ('run_capped own kill still reads 137', f'{STATS_HEAD} 0 3', 137, 'part', 137),
    ('a timeout still reads 124', f'{STATS_HEAD} 0 0', 124, 'whole', 124),
    ('a pass still reads 0', f'{STATS_HEAD} 0 0', 0, 'whole', 0),
)


@pytest.fixture(scope='module')
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A private copy of the scripts under test, from SOURCE, and the two stubs beside them."""
    root = tmp_path_factory.mktemp('guards_exec_tree')

    # The scripts at the paths runner_guards.sh derives its root and scope_exec.sh from
    library = root / 'scripts' / 'lib'
    library.mkdir(parents=True)
    for name in ('runner_guards.sh', 'host_profile.sh'):
        shutil.copy2(SOURCE / 'scripts' / 'lib' / name, library / name)
    shutil.copy2(SOURCE / 'scripts' / 'scope_exec.sh', root / 'scripts' / 'scope_exec.sh')

    # Each stub in a directory of its own, so that a test puts on PATH only those it needs
    for directory, name, text in (('stub-bin', 'srun', STUB), ('stub-nproc', 'nproc', NPROC_STUB)):
        (root / directory).mkdir()
        stub = root / directory / name
        stub.write_text(text)
        stub.chmod(0o755)
    return root


@pytest.fixture(scope='module')
def node_cpus() -> int:
    """The node's own CPU count, as `nproc --all` reads it: sysconf's configured CPUs.

    A node of one CPU has no part to hold, so the cases below need two or more.
    """
    configured = os.sysconf('SC_NPROCESSORS_CONF')
    assert configured >= 2, f'this node has {configured} CPU(s); a part-node case needs at least two'
    return configured


def _environment(tmp_path: Path, tree: Path, **settings: str) -> dict[str, str]:
    """The child's environment: this one, less every knob and job marker, plus settings."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in _INHERITED_KNOBS and not name.startswith(('SLURM_', 'GUARDS_'))
    }
    child_tmp = tmp_path / 'child-tmp'
    child_tmp.mkdir(exist_ok=True)
    environment.update(
        HOST_PROFILE='none',
        GUARDS_HOST_CONF=str(tmp_path / 'no-host.conf'),
        GUARDS_TEST_LIB=str(tree / 'scripts' / 'lib'),
        TMPDIR=str(child_tmp),
    )
    environment.update(settings)
    return environment


def _job_cpus(shape: str, node_cpus: int) -> dict[str, str]:
    """SLURM_JOB_CPUS_PER_NODE for one job shape, or nothing for 'none'.

    'whole' is the node's own count, 'part' one fewer, and 'whole_two' the
    node's count in SLURM's form for two such nodes.
    """
    values = {'whole': str(node_cpus), 'part': str(node_cpus - 1), 'whole_two': f'{node_cpus}(x2)'}
    if shape == 'none':
        return {}
    return {'SLURM_JOB_CPUS_PER_NODE': values[shape]}


def _run_guards_exec(
    tmp_path: Path,
    tree: Path,
    backend: str,
    stub_status: int,
    stats_line: str | None,
    stub_directories: tuple[str, ...] = ('stub-bin',),
    **settings: str,
) -> tuple[int, list[str]]:
    """Run guards_exec once through HARNESS, with the named stub directories first on PATH.

    Returns guards_exec's status and the arguments the stub srun (or the stub
    interpreter) was given.
    """
    out = tmp_path / 'out'
    out.mkdir()
    search_path = os.pathsep.join([*(str(tree / directory) for directory in stub_directories), os.environ['PATH']])
    environment = _environment(
        tmp_path,
        tree,
        PATH=search_path,
        HARNESS_BACKEND=backend,
        HARNESS_OUT=str(out),
        HARNESS_STUB=str(tree / 'stub-bin' / 'srun'),
        STUB_ARGUMENTS_FILE=str(out / 'arguments'),
        STUB_STATUS=str(stub_status),
        STUB_STATS_LINE=stats_line or '',
        **settings,
    )
    finished = subprocess.run(
        ['bash', '-c', HARNESS], cwd=out, env=environment, capture_output=True, text=True, timeout=60
    )
    status_file = out / 'status'
    assert status_file.is_file(), (
        f'the harness wrote no status: exit {finished.returncode}, stderr ends {finished.stderr[-1500:]!r}'
    )
    arguments_file = out / 'arguments'
    assert arguments_file.is_file(), f'the stub never ran: stderr ends {finished.stderr[-1500:]!r}'
    return int(status_file.read_text()), arguments_file.read_text().splitlines()


@pytest.mark.parametrize(
    ('stats_line', 'srun_status', 'shape', 'expected'),
    [case[1:] for case in VERDICTS],
    ids=[case[0] for case in VERDICTS],
)
def test_the_srun_branch_reads_an_oom_kill_from_the_stats_file(
    tree: Path,
    node_cpus: int,
    tmp_path: Path,
    stats_line: str | None,
    srun_status: int,
    shape: str,
    expected: int,
) -> None:
    """srun exits 1 for an OOM-killed step; the stats file decides between CAPPED and srun's status."""
    status, _ = _run_guards_exec(tmp_path, tree, 'srun', srun_status, stats_line, **_job_cpus(shape, node_cpus))
    assert status == expected, (
        f'stats {stats_line!r}, srun exit {srun_status}, job {_job_cpus(shape, node_cpus)} on a node of '
        f'{node_cpus} CPUs: guards_exec returned {status}, expected {expected}'
    )


@pytest.mark.parametrize(
    ('job_cpus', 'expected'),
    [('48', 1), (str(STUB_NODE_CPUS), 137)],
    ids=[f'a job of 48 on a node of {STUB_NODE_CPUS} shares it', f'a job of {STUB_NODE_CPUS} holds it'],
)
def test_the_node_size_is_what_nproc_all_reports(tree: Path, tmp_path: Path, job_cpus: str, expected: int) -> None:
    """An OOM kill with no limit event, on a node the stub nproc reports as 96 CPUs: the job's share decides."""
    real_nproc = shutil.which('nproc')
    assert real_nproc is not None, 'no nproc on PATH for the stub to pass calls to'
    status, _ = _run_guards_exec(
        tmp_path,
        tree,
        'srun',
        1,
        f'{STATS_HEAD} 1 0',
        stub_directories=('stub-bin', 'stub-nproc'),
        SLURM_JOB_CPUS_PER_NODE=job_cpus,
        STUB_NODE_CPUS=str(STUB_NODE_CPUS),
        STUB_REAL_NPROC=real_nproc,
    )
    assert status == expected, (
        f'a job of {job_cpus} CPUs on a node of {STUB_NODE_CPUS}: guards_exec returned {status}, expected {expected}'
    )


def test_the_srun_branch_passes_no_extra_option_by_default(tree: Path, tmp_path: Path) -> None:
    """With GUARDS_RUN_CAPPED_EXTRA left empty, the command follows run_capped.py's own options."""
    _, arguments = _run_guards_exec(tmp_path, tree, 'srun', 0, f'{STATS_HEAD} 0 0')
    rss = str(tmp_path / 'out' / 'rss')
    assert arguments[arguments.index('--started-file') :] == ['--started-file', f'{rss}.started', '--', 'true']


def test_the_srun_branch_passes_the_extra_options_before_the_command(tree: Path, tmp_path: Path) -> None:
    """GUARDS_RUN_CAPPED_EXTRA reaches run_capped.py after its own options, each word intact."""
    _, arguments = _run_guards_exec(tmp_path, tree, 'srun', 0, f'{STATS_HEAD} 0 0', HARNESS_EXTRA='|'.join(EXTRA_WORDS))
    rss = str(tmp_path / 'out' / 'rss')
    assert arguments[arguments.index('--started-file') :] == [
        '--started-file',
        f'{rss}.started',
        *EXTRA_WORDS,
        '--',
        'true',
    ]
    # The step itself, before scope_exec.sh, is what it is without the extra options
    assert arguments[: arguments.index('bash')] == [
        '--exact',
        '--nodes=1',
        '--ntasks=1',
        '--cpus-per-task=1',
        '--mem=1024M',
        '--job-name=spintropy-ex',
        '--export=ALL',
        '--mpi=none',
    ]


def test_the_plain_branch_never_passes_the_extra_options(tree: Path, tmp_path: Path) -> None:
    """Only the srun branch takes GUARDS_RUN_CAPPED_EXTRA; the plain one gives run_capped.py its own options only."""
    _, arguments = _run_guards_exec(tmp_path, tree, 'plain', 0, None, HARNESS_EXTRA='|'.join(EXTRA_WORDS))
    rss = str(tmp_path / 'out' / 'rss')
    assert arguments == [
        str(tree / 'scripts' / 'run_capped.py'),
        '--limit-gb',
        '1',
        '--timeout',
        '60',
        '--peak-file',
        rss,
        '--',
        'taskset',
        '-c',
        '',
        'true',
    ]


def _own_cgroup() -> Path | None:
    """This process's cgroup v2 directory, read from /proc/self/cgroup, or None."""
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            return Path('/sys/fs/cgroup' + line.split(':', 2)[2])
    return None


def test_scope_exec_writes_the_job_limit_events_as_a_fifth_field(tree: Path, tmp_path: Path) -> None:
    """Five fields: a count of the job's limit events inside a SLURM job's cgroup, '-' outside one."""
    # scope_exec.sh writes its stats file only where it can read this cgroup's peak
    cgroup = _own_cgroup()
    try:
        peak = int((cgroup / 'memory.peak').read_text()) if cgroup is not None else 0
    except (OSError, ValueError):
        peak = 0
    if peak <= 0:
        pytest.skip('no readable memory.peak in this cgroup, so scope_exec.sh writes no stats file here')

    # Whether a job cgroup encloses this one, read here and not through the code under test
    in_job = cgroup is not None and any(part.startswith('job_') for part in cgroup.parts)

    # The real scope_exec.sh, in this process's own cgroup, on a command that exits 3
    stats = tmp_path / 'stats'
    finished = subprocess.run(
        ['bash', str(tree / 'scripts' / 'scope_exec.sh'), 'bash', '-c', 'exit 3'],
        cwd=tmp_path,
        env=_environment(tmp_path, tree, SCOPE_STATS_FILE=str(stats)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert stats.is_file(), f'no stats file: exit {finished.returncode}, stderr {finished.stderr[-1500:]!r}'
    fields = stats.read_text().split()
    assert len(fields) == 5, f'the stats line {fields!r} does not have five fields'
    assert all(field.isdigit() for field in fields[:4]), f'the stats line {fields!r}'
    if in_job:
        assert fields[4].isdigit(), f'inside job cgroup {cgroup}, the fifth field is {fields[4]!r}, not a count'
    else:
        assert fields[4] == '-', f'outside a job cgroup, the fifth field is {fields[4]!r}, not -'
    assert f'SCOPE_JOB_LIMIT_EVENTS {fields[4]}' in finished.stdout.splitlines()


@pytest.mark.parametrize(
    ('settings', 'expected'),
    [
        ({}, 'mask'),
        ({'OMP_NUM_THREADS': '1'}, '1'),
        ({'OMP_NUM_THREADS': 'above the mask'}, 'mask'),
        ({'OMP_THREAD_LIMIT': '1'}, '1'),
        ({'NCORES': '7', 'OMP_NUM_THREADS': 'above the mask'}, '7'),
    ],
    ids=[
        'with neither OpenMP variable it is the mask',
        'under OMP_NUM_THREADS=1 it is 1',
        'under an OMP_NUM_THREADS above the mask it is the mask',
        'under OMP_THREAD_LIMIT=1 it is 1',
        'NCORES overrides both',
    ],
)
def test_guards_ncores_never_exceeds_the_cpu_mask(
    tree: Path, tmp_path: Path, settings: dict[str, str], expected: str
) -> None:
    """The smaller of the mask's size and nproc, which prints OMP_NUM_THREADS whenever that is set."""
    # The mask the child inherits, read here through sched_getaffinity
    mask_size = len(os.sched_getaffinity(0))
    resolved = {name: str(mask_size + 5) if value == 'above the mask' else value for name, value in settings.items()}

    # guards_ncores as a runner reads it, with only this case's variables set
    finished = subprocess.run(
        ['bash', '-c', NCORES_HARNESS],
        cwd=tmp_path,
        env=_environment(tmp_path, tree, **resolved),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, finished.stderr[-1500:]
    wanted = str(mask_size) if expected == 'mask' else expected
    assert finished.stdout.strip() == wanted, (
        f'{resolved} on a mask of {mask_size} CPUs: guards_ncores printed {finished.stdout.strip()!r}, '
        f'expected {wanted}'
    )


#: A runner's view of one example: guards_exec, then guards_collect and
#: guards_status from the same shell, as oneoff.sbatch calls them. Prints the
#: ledger's verdict, the exit status, the peak kB and the CPU seconds.
LEDGER_HARNESS = r"""
. "$GUARDS_TEST_LIB/runner_guards.sh" || exit 90
GUARDS_BACKEND=srun
guards_exec "$HARNESS_OUT/stats" "$HARNESS_OUT/rss" 1 60 "" -- true
status=$?
guards_collect "$HARNESS_OUT/stats" "$HARNESS_OUT/rss"
printf '%s %s %s %s\n' "$(guards_status "$status")" "$status" "$GUARDS_PEAK_KB" "$GUARDS_CPU_S"
"""


@pytest.mark.parametrize(
    ('stats_line', 'shape', 'expected'),
    [
        ('2097152 9 7250000 1 1', 'part', 'CAPPED 137 2097152 7.250'),
        ('2097152 9 7250000 1 0', 'whole', 'CAPPED 137 2097152 7.250'),
        ('2097152 9 7250000 1 0', 'part', 'FAIL 1 2097152 7.250'),
        ('2097152 9 7250000 1', 'part', 'FAIL 1 2097152 7.250'),
        ('2097152 9 7250000 1', 'whole', 'CAPPED 137 2097152 7.250'),
    ],
    ids=[
        'a step OOM-killed at its job limit reaches the ledger as CAPPED',
        'a step OOM-killed in a whole-node job reaches the ledger as CAPPED',
        'a node-wide kill in a shared node reaches the ledger as FAIL',
        'a four-field stats line in a shared node stays FAIL',
        'a four-field stats line in a whole-node job is CAPPED',
    ],
)
def test_an_oom_killed_step_reaches_the_ledger_with_its_peak_and_cpu(
    tree: Path, node_cpus: int, tmp_path: Path, stats_line: str, shape: str, expected: str
) -> None:
    """srun exits 1 for the OOM-killed step, as slurmstepd makes it; the row a runner writes is read here.

    The verdict comes from guards_status, and the peak and CPU time from
    guards_collect, which must still read fields 1 and 3 of a five-field line:
    2097152 kB and 7250000 us, so 7.250 s.
    """
    out = tmp_path / 'out'
    out.mkdir()
    environment = _environment(
        tmp_path,
        tree,
        PATH=os.pathsep.join([str(tree / 'stub-bin'), os.environ['PATH']]),
        HARNESS_OUT=str(out),
        STUB_ARGUMENTS_FILE=str(out / 'arguments'),
        STUB_STATUS='1',
        STUB_STATS_LINE=stats_line,
        **_job_cpus(shape, node_cpus),
    )
    finished = subprocess.run(
        ['bash', '-c', LEDGER_HARNESS], cwd=out, env=environment, capture_output=True, text=True, timeout=60
    )
    assert finished.returncode == 0, finished.stderr[-1500:]
    assert finished.stdout.strip().splitlines()[-1] == expected, (
        f'stats {stats_line!r}, job {shape}: the runner read {finished.stdout.strip()!r}, expected {expected!r}'
    )


#: guards_status as a runner calls it, on the exit status a test chooses.
STATUS_HARNESS = r"""
. "$GUARDS_TEST_LIB/runner_guards.sh" || exit 90
guards_status "$HARNESS_STATUS"
"""

#: (case, guards_exec's status, the ledger's verdict)
STATUSES = (
    ('0 is PASS', 0, 'PASS'),
    ('137 is CAPPED', 137, 'CAPPED'),
    ('124 is TIMEOUT', 124, 'TIMEOUT'),
    ('75, run_capped no-verdict exit, is HARNESS', 75, 'HARNESS'),
    ('1 is FAIL', 1, 'FAIL'),
    ('74 is FAIL', 74, 'FAIL'),
    ('76 is FAIL', 76, 'FAIL'),
)


@pytest.mark.parametrize(('status', 'verdict'), [case[1:] for case in STATUSES], ids=[case[0] for case in STATUSES])
def test_guards_status_books_each_exit_status(tree: Path, tmp_path: Path, status: int, verdict: str) -> None:
    """75, run_capped.py's NO_VERDICT, is HARNESS, which the one-off sweep runs again; its neighbours stay FAIL."""
    finished = subprocess.run(
        ['bash', '-c', STATUS_HARNESS],
        cwd=tmp_path,
        env=_environment(tmp_path, tree, HARNESS_STATUS=str(status)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, finished.stderr[-1500:]
    assert finished.stdout.strip() == verdict, f'exit {status} was booked {finished.stdout.strip()!r}'


def test_a_no_verdict_step_reaches_the_ledger_as_harness(tree: Path, node_cpus: int, tmp_path: Path) -> None:
    """srun passes run_capped.py's 75 through, with no OOM kill in the stats file: the runner's row is HARNESS."""
    out = tmp_path / 'out'
    out.mkdir()
    environment = _environment(
        tmp_path,
        tree,
        PATH=os.pathsep.join([str(tree / 'stub-bin'), os.environ['PATH']]),
        HARNESS_OUT=str(out),
        STUB_ARGUMENTS_FILE=str(out / 'arguments'),
        STUB_STATUS='75',
        STUB_STATS_LINE='2097152 9 7250000 0 0',
        **_job_cpus('whole', node_cpus),
    )
    finished = subprocess.run(
        ['bash', '-c', LEDGER_HARNESS], cwd=out, env=environment, capture_output=True, text=True, timeout=60
    )
    assert finished.returncode == 0, finished.stderr[-1500:]
    assert finished.stdout.strip().splitlines()[-1] == 'HARNESS 75 2097152 7.250'


def test_guards_ncores_under_a_one_cpu_taskset_ignores_a_larger_omp_num_threads(tree: Path, tmp_path: Path) -> None:
    """A one-CPU mask under a larger OMP_NUM_THREADS: taskset to a single CPU, OMP_NUM_THREADS=9, and the count is 1.

    GNU nproc alone prints 9 there; the mask is set here by taskset, not read
    from this process.
    """
    taskset = shutil.which('taskset')
    if taskset is None:
        pytest.skip('no taskset on PATH to set a one-CPU mask')
    one_cpu = str(min(os.sched_getaffinity(0)))
    finished = subprocess.run(
        [taskset, '-c', one_cpu, 'bash', '-c', NCORES_HARNESS],
        cwd=tmp_path,
        env=_environment(tmp_path, tree, OMP_NUM_THREADS='9'),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, finished.stderr[-1500:]
    assert finished.stdout.strip() == '1', f'on CPU {one_cpu} alone, guards_ncores printed {finished.stdout.strip()!r}'
