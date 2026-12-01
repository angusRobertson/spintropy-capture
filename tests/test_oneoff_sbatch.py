"""oneoff.sbatch reads a log from its file, keeps a capped log of every attempt, and sizes the step from the job.

WHAT THIS PINS. The job script reads the log from its file and never holds it
in a shell variable (`OUTPUT=$(cat "$LOG")`):

* `echo "$OUTPUT" | grep -q '^SPINACH_RELEASE_SHIM 1$'` under `set -o pipefail`
  fails whenever grep exits at its match before echo has written the whole
  log, on a log larger than a pipe's buffer and, as a race, on a smaller one,
  and the MATLAB row loses "+shim";
* bash dies on a log over 1 GiB held that way;
* a COMPUTE_S can follow a worker's unterminated line on the same line, so
  it is found anywhere on a line, not only at its start;
* every attempt keeps a log of its own, a PASS included, and none is written
  over another's.

It also starts Python unbuffered, so a killed run's last output reaches the
log; reads the commit and src/'s state when the job starts; gives the step the
memory the job was given; passes run_capped.py its watchdog options; and books
run_capped's no-verdict exit, 75, as HARNESS. Only oneoff.conf may turn the
start check off: an SRC_CHECK=0 in the environment of the shell that started
the sweep, which sbatch hands on to every task, does not.

Three branches are pinned against mutants that drop them: a step that never
started or was killed from outside keeps its log as launch.err; a log holding a
NUL byte is still read as text, where grep would print none of its lines; and a
job that names no memory keeps the reason as launch.err.

HOW. Each test runs the real job script, copied with the libraries it sources
from SCRIPTS_UNDER_TEST (the repository by default; a run against old code or
a mutant points it at a copy of those), in a throwaway project of its own: a
git repository holding a src/ file, a roster row, a mirror with one .m, and
stand-ins for srun, MATLAB and the project's interpreter. The srun stand-in
records its arguments and environment, writes the started marker and the peak
file run_capped.py would leave (a test may withhold either) and the stats line
scope_exec.sh would, prints a fixture log, and exits with the status the test
chooses. Every child runs with HOST_PROFILE=none, no host.conf, and no SLURM,
GUARDS, git, OpenMP, Python-buffering or SRC_CHECK variable inherited from the
shell that runs pytest.

THE GPU ARM. A RUNDIR whose oneoff.conf says DEVICE='gpu' runs each job on a
GPU node. Its tests use a stand-in nvidia-smi, which names a card (or none),
plays a sampler that writes fixture samples and one more line when it is
stopped, and records every call; and a host profile, written into the
throwaway project, that records what host_env_setup and host_env_teardown were
asked for. They pin what a GPU job adds (the step's GPU, the GPU stack on a
Python side, SPINTROPY_FORCE_GPU for a forced Python side alone, the check
that the job sees a card, the sampler, the fragment's extra lines, field 13 of
a Python row) and that a CPU job has none of it.

THE REPOSITORY WATCHED. A harness that is a repository of its own, with the
package a separate checkout linked at src/, names that checkout as
SPINTROPY_REPO in oneoff.conf. Its tests add a second git repository beside
the project and pin that the job then reads src/, the commit and the counts
of changed paths in that repository and not in its own, and that a
SPINTROPY_REPO in the job's environment names nothing.

THE POOL. A run prints SPINTROPY_POOL_OPEN_S=<seconds> for every
parallel pool it opened (a MATLAB side does so far), and every fragment says
how many (pool_opens) and their seconds together (pool_s). The last tests pin
the two lines for a run with one opening, several and none, whichever side's
log holds them; that a line which cannot be read as a number leaves pool_s "-"
and the row, the captures and the job's exit as they were; and that a fragment
written before the example ran says none.

Two groups hold without trusting this module's own reading of the job script.
The kept log is compared byte for byte with the log it came from, at the cap's
boundary and over it, and the line that marks a cut must account for every
byte left out. The watchdogs are run for real: a second srun stand-in runs the
real run_capped.py on the options and command the job gave it, with only the
start deadline and the exit grace shortened, so a MATLAB that never prints its
release, and one that hangs after its COMPUTE_S line, reach the row through
the code that would decide them in a job.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from _paths import ROOT

#: Where the scripts under test come from: the repository, or a copy of old code or a mutant.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

#: The run_capped.py the watchdog tests run for real: SOURCE's when it holds one, else the repository's.
RUN_CAPPED = (
    SOURCE / 'scripts' / 'run_capped.py'
    if (SOURCE / 'scripts' / 'run_capped.py').is_file()
    else ROOT / 'scripts' / 'run_capped.py'
)

#: The scripts the job runs, by their path in the project; oneoff_job.sh only where SOURCE has it.
SCRIPTS = (
    'scripts/submit/slurm/oneoff.sbatch',
    'scripts/lib/runner_guards.sh',
    'scripts/lib/host_profile.sh',
    'scripts/lib/oneoff_job.sh',
    'scripts/scope_exec.sh',
)

#: The example of every test, its flattened name, and the job id of a first attempt.
EXAMPLE = 'a/b.py'
FLAT = 'a_b.py'
JOB = 901

#: The most of one attempt's log that is kept, 1 MiB, and room for the line that marks the cut.
CAP_BYTES = 1048576
CUT_LINE_ROOM = 400

#: The fields of a stats line scope_exec.sh leaves: peak kB, tasks, CPU microseconds, OOM kills, job limit events.
STATS_LINE = '1048576 3 5000000 0 0'

#: What a MATLAB side's run_capped.py is given after --started-file, before the command; <LOG> is the job's log.
WATCHDOGS = (
    '--watch-file',
    '<LOG>',
    '--start-pattern',
    '^MATLAB_RELEASE ',
    '--start-deadline',
    '600',
    '--done-pattern',
    '^COMPUTE_S ',
    '--exit-grace',
    '300',
)

#: A stand-in for srun: records its arguments and environment, leaves the started
#: marker, the peak file and the stats line where the real step would (the first
#: two unless STUB_STARTED or STUB_PEAK is 0), drops a capture into the job's
#: capture directory, prints the fixture log and exits with the chosen status.
SRUN_STUB = r"""#!/bin/bash
printf '%s\n' "$@" > "$STUB_RECORD/srun.args"
env > "$STUB_RECORD/srun.env"
arguments=("$@")
for ((k = 0; k < ${#arguments[@]}; k++)); do
    case "${arguments[k]}" in
        --peak-file) peak="${arguments[k + 1]}" ;;
        --started-file) started="${arguments[k + 1]}" ;;
    esac
done
if [ "${STUB_STARTED:-1}" = "1" ]; then
    : > "$started"
fi
if [ "${STUB_PEAK:-1}" = "1" ]; then
    echo "1048576 3" > "$peak"
fi
printf '%s\n' "$STUB_STATS_LINE" > "$SCOPE_STATS_FILE"
mkdir -p "$NAISS_TMP/oneoff-$SLURM_JOB_ID/capture"
echo capture > "$NAISS_TMP/oneoff-$SLURM_JOB_ID/capture/a__b.npz"
cat "$STUB_LOG"
exit "$STUB_STATUS"
"""

#: A stand-in for the project's interpreter, which the job calls only to build a
#: MATLAB working root: it links the fake mirror's top-level entries into it, as
#: instrument_examples.py's workdir() does.
PYTHON_STUB = r"""#!/bin/bash
project="$(cd "$(dirname "$0")/../.." && pwd)"
if [ "${1##*/}" = "instrument_examples.py" ] && [ "$2" = "workdir" ]; then
    mkdir -p "$5/examples/$(dirname "$4")"
    for entry in etc experiments interfaces kernel fix_path.m; do
        ln -s "$project/Spinach-main-live/$entry" "$5/$entry"
    done
    exit 0
fi
echo "the stand-in interpreter was called as: $*" >&2
exit 3
"""

#: A stand-in for MATLAB, which the srun stand-in never runs.
MATLAB_STUB = '#!/bin/bash\nexit 3\n'

#: Every variable of the shell that runs pytest that the job or git would read.
WITHHELD_PREFIXES = ('SLURM_', 'GUARDS_', 'GIT_', 'OMP_', 'SPINTROPY_', 'HOST_')
WITHHELD_NAMES = (
    'PYTHONUNBUFFERED',
    'PYTHONPATH',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'MATLAB',
    'NAISS_TMP',
    'SNIC_TMP',
    'TMPDIR',
    'DISPLAY',
    'SCOPE_STATS_FILE',
    'TOTAL_GB',
    'NCORES',
    'MEM_FRACTION',
    'IDLE_NOT_FREE_GB',
    'SRC_CHECK',
)


@dataclass
class Job:
    """What one run of the job script left: its fragment, its kept logs, and what srun was given."""

    returncode: int
    output: str
    row: list[str]
    facts: dict[str, str]
    kept: dict[str, Path]
    srun_arguments: list[str] | None
    srun_environment: dict[str, str] | None
    log: Path
    published: list[str]


def _git(project: Path, *arguments: str) -> str:
    """git in the throwaway project, with no configuration but its own."""
    finished = subprocess.run(
        [
            'git',
            '-c',
            'user.name=test',
            '-c',
            'user.email=test@example.invalid',
            '-c',
            'commit.gpgsign=false',
            *arguments,
        ],
        cwd=project,
        env={
            **_clean_environment(),
            'GIT_CONFIG_GLOBAL': os.devnull,
            'GIT_CONFIG_NOSYSTEM': '1',
            'GIT_CEILING_DIRECTORIES': str(project.parent),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, f'git {arguments}: {finished.stderr}'
    return finished.stdout.strip()


def _clean_environment() -> dict[str, str]:
    """This process's environment, less every variable the job or git would read."""
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(WITHHELD_PREFIXES) and name not in WITHHELD_NAMES
    }


def _write_executable(path: Path, text: str) -> None:
    """A script at path, executable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A throwaway project: the scripts under test, stand-ins, a roster row and a mirror, committed in git."""
    root = tmp_path / 'project'

    # The scripts under test, at the paths the job script and the libraries derive
    for relative in SCRIPTS:
        if (SOURCE / relative).is_file():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SOURCE / relative, root / relative)

    # The example on both sides: a src/ file, its roster row, and its .m with the mirror's code beside it
    (root / 'src' / 'spintropy' / 'examples' / 'a').mkdir(parents=True)
    (root / 'src' / 'spintropy' / 'examples' / 'a' / 'b.py').write_text('print("b")\n')
    (root / 'Validation' / 'corpus').mkdir(parents=True)
    (root / 'Validation' / 'corpus' / 'roster.txt').write_text(f'{EXAMPLE}\t{EXAMPLE}\n')
    mirror = root / 'Spinach-main-live'
    (mirror / 'examples' / 'a').mkdir(parents=True)
    (mirror / 'examples' / 'a' / 'b.m').write_text('disp(1);\n')
    for directory in ('etc', 'experiments', 'interfaces', 'kernel'):
        (mirror / directory).mkdir()
        (mirror / directory / 'readme.txt').write_text(directory + '\n')
    (mirror / 'fix_path.m').write_text('% fix_path\n')

    # The stand-ins: the interpreter in the project, srun and MATLAB on a path of their own
    _write_executable(root / '.venv' / 'bin' / 'python', PYTHON_STUB)
    _write_executable(tmp_path / 'stub-bin' / 'srun', SRUN_STUB)
    _write_executable(tmp_path / 'stub-bin' / 'matlab', MATLAB_STUB)

    # One commit holding all of it, which oneoff.conf names
    _git(root, 'init', '-q')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '-m', 'the project')
    return root


def _make_log(path: Path, lines: list[str], filler_bytes: int = 0, filler_at: int = 0) -> Path:
    """A fixture log: the lines, with filler lines of about filler_bytes inserted before line filler_at."""
    filler_line = 'progress: a worker reports on its slice of the powder grid ' + '.' * 40 + '\n'
    filler = filler_line * (filler_bytes // len(filler_line) + (1 if filler_bytes else 0))
    text = (
        ''.join(line + '\n' for line in lines[:filler_at]) + filler + ''.join(line + '\n' for line in lines[filler_at:])
    )
    path.write_text(text)
    return path


def _run_job(
    tmp_path: Path,
    project: Path,
    side: str,
    log: Path,
    *,
    status: int = 0,
    attempt: int = 1,
    job: int = JOB,
    cpus: int = 1,
    memory: dict[str, str] | None = None,
    measure: bool = False,
    timeout_s: int = 60,
    extra_environment: dict[str, str] | None = None,
    fragment: bool = True,
) -> tuple[Job, int | None]:
    """Run the job script once as one array task, and read what it left.

    Returns the job's record and, with measure, the largest resident set of
    any process of its tree in kB (ru_maxrss of a fresh interpreter's children).
    timeout_s is the task's timeout, and extra_environment adds to the job's.
    With fragment False the job must leave no fragment, and the record's row
    and facts are empty.
    """
    stage = f'1-{side}-seconds'
    rundir = tmp_path / 'rundir'
    rundir.mkdir(exist_ok=True)
    # oneoff.conf names the project's commit, unless a test wrote its own first
    if not (rundir / 'oneoff.conf').exists():
        commit = _git(project, 'rev-parse', '--short', 'HEAD')
        (rundir / 'oneoff.conf').write_text(
            f"COMMIT='{commit}'\nMIRROR_HEAD='-'\nOUTPUT_ROOT='{tmp_path / 'out'}'\n"
            f"TEMPLATE='{tmp_path / 'template'}'\nTABLES='0'\n"
        )
    task_list = rundir / f'list-{job}.txt'
    task_list.write_text(f'{side}|{EXAMPLE}|{stage}|{timeout_s}|{cpus}|{attempt}\n')

    # This attempt's own record directory, and the job's own scratch
    record = tmp_path / f'record-{job}'
    record.mkdir()
    scratch = tmp_path / 'scratch'
    scratch.mkdir(exist_ok=True)
    child_tmp = tmp_path / 'child-tmp'
    child_tmp.mkdir(exist_ok=True)
    environment = {
        **_clean_environment(),
        'PATH': os.pathsep.join([str(tmp_path / 'stub-bin'), os.environ['PATH']]),
        'HOST_PROFILE': 'none',
        'GUARDS_HOST_CONF': str(tmp_path / 'no-host.conf'),
        'GIT_CONFIG_GLOBAL': os.devnull,
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CEILING_DIRECTORIES': str(tmp_path),
        'MATLAB': str(tmp_path / 'stub-bin' / 'matlab'),
        'NAISS_TMP': str(scratch),
        'TMPDIR': str(child_tmp),
        'SLURM_SUBMIT_DIR': str(project),
        'SLURM_ARRAY_TASK_ID': '0',
        'SLURM_ARRAY_JOB_ID': str(job - 1),
        'SLURM_JOB_ID': str(job),
        'SLURM_CPUS_PER_TASK': str(cpus),
        'STUB_RECORD': str(record),
        'STUB_LOG': str(log),
        'STUB_STATUS': str(status),
        'STUB_STATS_LINE': STATS_LINE,
        **(memory if memory is not None else {'SLURM_MEM_PER_CPU': '5300'}),
        **(extra_environment or {}),
    }
    command = ['bash', str(project / 'scripts' / 'submit' / 'slurm' / 'oneoff.sbatch'), str(rundir), str(task_list)]
    peak_kb = None
    if measure:
        # A fresh interpreter, so that its children's largest resident set is this job's alone
        wrapper = (
            'import resource, subprocess, sys; '
            'finished = subprocess.run(sys.argv[1:], capture_output=True, text=True); '
            'sys.stdout.write(finished.stdout + finished.stderr); '
            'print(f"\\nMAXRSS_KB {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss} {finished.returncode}")'
        )
        finished = subprocess.run(
            [sys.executable, '-I', '-c', wrapper, *command],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        last = finished.stdout.strip().splitlines()[-1].split()
        assert last[0] == 'MAXRSS_KB', finished.stdout[-1500:] + finished.stderr[-1500:]
        peak_kb, returncode, output = int(last[1]), int(last[2]), finished.stdout
    else:
        finished = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120)
        returncode, output = finished.returncode, finished.stdout + finished.stderr

    # The fragment, the kept logs, and what srun was given
    fragments = sorted((rundir / 'frag' / side).glob(f'*.{job}.row'))
    assert len(fragments) == (1 if fragment else 0), (
        f'expected {"one" if fragment else "no"} fragment of job {job}, found {fragments}; '
        f'the job said:\n{output[-3000:]}'
    )
    lines = fragments[0].read_text().splitlines() if fragment else ['']
    facts = dict(line.split('=', 1) for line in lines[1:] if '=' in line)
    kept = {
        str(path.relative_to(rundir / stage)): path
        for directory in ('errors', 'logs')
        for path in sorted((rundir / stage / directory).glob('*'))
        if path.is_file()
    }
    srun_arguments = (record / 'srun.args').read_text().splitlines() if (record / 'srun.args').exists() else None
    srun_environment = None
    if (record / 'srun.env').exists():
        srun_environment = dict(
            line.split('=', 1) for line in (record / 'srun.env').read_text().splitlines() if '=' in line
        )
    published_directory = tmp_path / 'out' / f'{side}-data'
    published = sorted(path.name for path in published_directory.glob('*')) if published_directory.is_dir() else []
    return (
        Job(
            returncode=returncode,
            output=output,
            row=lines[0].split('|'),
            facts=facts,
            kept=kept,
            srun_arguments=srun_arguments,
            srun_environment=srun_environment,
            log=scratch / f'oneoff-{job}' / 'example.log',
            published=published,
        ),
        peak_kb,
    )


# ------------------------------------------------------------ the release ---

#: (case, the log's lines, filler bytes, the line the filler goes before, field 13)
RELEASES = (
    (
        'the shim line near the start of a 2 MiB log',
        ['MATLAB_RELEASE R2025b', 'SPINACH_RELEASE_SHIM 1', 'EXAMPLE_EXIT 0', 'COMPUTE_S 12.345'],
        2 * 1048576,
        2,
        'R2025b+shim',
    ),
    (
        'the release and shim lines at the end of a log over 64 KiB',
        ['MATLAB_RELEASE R2025b', 'SPINACH_RELEASE_SHIM 1', 'EXAMPLE_EXIT 0', 'COMPUTE_S 12.345'],
        100 * 1024,
        0,
        'R2025b+shim',
    ),
    (
        'no shim line in a 2 MiB log',
        ['MATLAB_RELEASE R2026a', 'SPINACH_RELEASE_SHIM 0', 'EXAMPLE_EXIT 0', 'COMPUTE_S 12.345'],
        2 * 1048576,
        2,
        'R2026a',
    ),
)


@pytest.mark.parametrize(
    ('lines', 'filler_bytes', 'filler_at', 'expected'),
    [case[1:] for case in RELEASES],
    ids=[case[0] for case in RELEASES],
)
def test_the_release_and_its_shim_are_read_from_the_log_file(
    tmp_path: Path, project: Path, lines: list[str], filler_bytes: int, filler_at: int, expected: str
) -> None:
    """Field 13 of a MATLAB row is the release the log states, with +shim when the shim answered, at any log size."""
    log = _make_log(tmp_path / 'fixture.log', lines, filler_bytes, filler_at)
    job, _ = _run_job(tmp_path, project, 'matlab', log)
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.row[12] == expected, f'field 13 reads {job.row[12]!r}, expected {expected!r}'


# ------------------------------------------------------------- COMPUTE_S ---

#: (case, the log's lines, field 7)
COMPUTE_TIMES = (
    ('at the start of its line', ['starting', 'COMPUTE_S 12.345'], '12.345'),
    ('after a worker line with no newline', ['starting', 'worker 3: 50% of the gridCOMPUTE_S 3.250'], '3.250'),
    ('the last of two', ['COMPUTE_S 1.000', 'more output', 'COMPUTE_S 2.500'], '2.500'),
    ('none in the log', ['starting', 'Traceback (most recent call last):'], '-'),
)


@pytest.mark.parametrize(
    ('lines', 'expected'), [case[1:] for case in COMPUTE_TIMES], ids=[case[0] for case in COMPUTE_TIMES]
)
def test_compute_s_is_found_anywhere_on_a_line(tmp_path: Path, project: Path, lines: list[str], expected: str) -> None:
    """Field 7 is the body time of the log's last COMPUTE_S, wherever on its line it starts."""
    log = _make_log(tmp_path / 'fixture.log', lines)
    job, _ = _run_job(tmp_path, project, 'python', log)
    assert job.row[6] == expected, f'field 7 reads {job.row[6]!r}, expected {expected!r}'


def test_a_log_holding_a_nul_byte_is_still_read(tmp_path: Path, project: Path) -> None:
    """A NUL byte anywhere in a log hides neither its COMPUTE_S nor its release.

    GNU grep takes a file holding a NUL for binary and prints none of its
    matching lines, only a note on stderr that it matches (grep 3.6), so
    without -a fields 7 and 13 would read '-'.
    """
    lines = [
        'MATLAB_RELEASE R2025b',
        'SPINACH_RELEASE_SHIM 1',
        'worker 3\x00 output',
        'EXAMPLE_EXIT 0',
        'COMPUTE_S 1.500',
    ]
    log = _make_log(tmp_path / 'fixture.log', lines)
    assert b'\x00' in log.read_bytes()
    job, _ = _run_job(tmp_path, project, 'matlab', log)
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.row[6] == '1.500', f'field 7 reads {job.row[6]!r}'
    assert job.row[12] == 'R2025b+shim', f'field 13 reads {job.row[12]!r}'


# ------------------------------------------------------------- the logs ---


def test_every_attempt_keeps_its_own_log(tmp_path: Path, project: Path) -> None:
    """A FAIL, a TIMEOUT and a PASS of one example leave three logs, none written over another."""
    # (attempt, job, status, the text only this attempt's log holds, where its log is kept)
    attempts = (
        (1, 901, 1, 'attempt one failed', f'errors/{FLAT}.a1.901.err'),
        (2, 902, 124, 'attempt two timed out', f'errors/{FLAT}.a2.902.err'),
        (3, 903, 0, 'attempt three passed', f'logs/{FLAT}.a3.903.log'),
    )
    kept: dict[str, Path] = {}
    for attempt, job_id, status, text, _ in attempts:
        log = _make_log(tmp_path / f'fixture-{attempt}.log', [text, 'COMPUTE_S 1.000'])
        job, _ = _run_job(tmp_path, project, 'python', log, status=status, attempt=attempt, job=job_id)
        kept = job.kept
    assert sorted(kept) == sorted(where for *_, where in attempts), f'kept {sorted(kept)}'
    for _, _, _, text, where in attempts:
        assert kept[where].read_text() == f'{text}\nCOMPUTE_S 1.000\n', f'{where} does not hold its own attempt whole'


def test_a_log_over_the_cap_keeps_its_head_and_tail(tmp_path: Path, project: Path) -> None:
    """A 3 MiB log is kept as its first and last half MiB with a line between; the row is read from all of it."""
    first, last = 'THE FIRST LINE OF THE LOG', 'THE LAST LINE OF THE LOG COMPUTE_S 7.500'
    log = _make_log(tmp_path / 'fixture.log', [first, 'Traceback (most recent call last):', last], 3 * 1048576, 1)
    job, _ = _run_job(tmp_path, project, 'python', log, status=1)
    assert job.row[0] == 'FAIL'
    assert job.row[6] == '7.500', 'the COMPUTE_S on the last line, beyond the kept head, was not read'
    kept = job.kept[f'errors/{FLAT}.a1.{JOB}.err']
    text = kept.read_bytes()
    assert len(text) <= CAP_BYTES + CUT_LINE_ROOM, f'the kept log is {len(text)} bytes, over the cap'
    assert text.startswith(first.encode()), 'the kept log does not begin as the log does'
    assert text.endswith((last + '\n').encode()), 'the kept log does not end as the log does'
    assert b'left out here' in text, 'the kept log does not say where it was cut'


def test_the_job_script_never_holds_the_log_in_memory(tmp_path: Path, project: Path) -> None:
    """With a 64 MiB log, no process of the job's tree grows to half the log's size.

    A shell that holds the log in a variable grows past the log's size, and
    above 1 GiB it dies; one that reads the file with grep, head and tail does
    not grow with the log.
    """
    log_bytes = 64 * 1048576
    log = _make_log(
        tmp_path / 'fixture.log', ['MATLAB_RELEASE R2025b', 'SPINACH_RELEASE_SHIM 1', 'COMPUTE_S 4.000'], log_bytes, 2
    )
    job, peak_kb = _run_job(tmp_path, project, 'matlab', log, measure=True)
    assert job.row[0] == 'PASS' and job.row[12] == 'R2025b+shim', job.output[-2000:]
    assert peak_kb is not None and peak_kb * 1024 < log_bytes // 2, (
        f'a process of the job grew to {peak_kb} kB beside a log of {log_bytes // 1024} kB'
    )


# --------------------------------------------------------- the no-verdict ---


def test_a_run_with_no_verdict_is_harness(tmp_path: Path, project: Path) -> None:
    """run_capped.py's exit 75 books HARNESS, which the sweep retries, keeps the log, and publishes no capture."""
    log = _make_log(tmp_path / 'fixture.log', ['run_capped: no line matched ^MATLAB_RELEASE  in 600 s'])
    job, _ = _run_job(tmp_path, project, 'matlab', log, status=75)
    assert job.row[0] == 'HARNESS', f'exit 75 was booked {job.row[0]}'
    assert job.row[2] == '75' and job.row[12] == 'no-verdict', job.row
    assert job.published == [], f'a run with no verdict published {job.published}'
    assert not (tmp_path / 'out' / 'matlab-text').exists(), 'a run with no verdict published its text'
    assert f'errors/{FLAT}.a1.{JOB}.launch.err' in job.kept, sorted(job.kept)


#: (case, what the srun stand-in leaves, srun's exit, field 13)
STEPS_WITH_NO_VERDICT = (
    ('a step that never started', {'STUB_STARTED': '0', 'STUB_PEAK': '0'}, 1, 'launched=0'),
    ('a step killed from outside', {'STUB_STARTED': '1', 'STUB_PEAK': '0'}, 143, 'launched=1'),
)


@pytest.mark.parametrize(
    ('leaves', 'status', 'reason'),
    [case[1:] for case in STEPS_WITH_NO_VERDICT],
    ids=[case[0] for case in STEPS_WITH_NO_VERDICT],
)
def test_a_step_with_no_verdict_keeps_its_log_as_launch_err(
    tmp_path: Path, project: Path, leaves: dict[str, str], status: int, reason: str
) -> None:
    """With no peak file, the example never started (no started marker) or was
    killed from outside (a marker): HARNESS, the whole log kept as launch.err,
    and no capture published."""
    log = _make_log(tmp_path / 'fixture.log', ['what the step printed', 'slurmstepd: error: *** STEP 901.0 ***'])
    job, _ = _run_job(tmp_path, project, 'python', log, status=status, extra_environment=leaves)
    assert job.row[0] == 'HARNESS' and job.row[12] == reason, f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert job.row[2] == str(status), job.row
    where = f'errors/{FLAT}.a1.{JOB}.launch.err'
    assert where in job.kept, f'no log kept at {where}; kept {sorted(job.kept)}'
    assert job.kept[where].read_bytes() == log.read_bytes(), 'the kept launch.err is not the log'
    assert job.published == [], f'a step with no verdict published {job.published}'


def test_a_verdict_publishes_its_capture(tmp_path: Path, project: Path) -> None:
    """The contrast to the no-verdict case: a MATLAB FAIL that ended by itself publishes its capture."""
    log = _make_log(tmp_path / 'fixture.log', ['MATLAB_RELEASE R2025b', 'EXAMPLE_EXIT 1', 'COMPUTE_S 2.000'])
    job, _ = _run_job(tmp_path, project, 'matlab', log, status=1)
    assert job.row[0] == 'FAIL'
    assert job.published == ['a__b.npz']


#: (side, the lines a run of that side prints)
TERMINAL_OUTPUT = (
    ('python', ['the example printed this', 'COMPUTE_S 2.000']),
    ('matlab', ['MATLAB_RELEASE R2025b', 'the example printed this', 'EXAMPLE_EXIT 0', 'COMPUTE_S 2.000']),
)


@pytest.mark.parametrize(('side', 'lines'), TERMINAL_OUTPUT, ids=[case[0] for case in TERMINAL_OUTPUT])
def test_a_verdict_publishes_its_terminal_output(tmp_path: Path, project: Path, side: str, lines: list[str]) -> None:
    """Each side's log lands in its own folder of the output root, under the capture's name, so the two pair."""
    log = _make_log(tmp_path / 'fixture.log', lines)
    job, _ = _run_job(tmp_path, project, side, log)
    assert job.row[0] == 'PASS', f'{job.row}; the job said:\n{job.output[-2000:]}'
    folder = tmp_path / 'out' / f'{side}-text'
    assert sorted(path.name for path in folder.iterdir()) == ['a__b.txt']
    assert (folder / 'a__b.txt').read_bytes() == log.read_bytes()


def test_the_last_attempt_of_a_side_is_the_terminal_output_kept(tmp_path: Path, project: Path) -> None:
    """A run that failed or timed out publishes its text too, and the attempt after it replaces it."""
    text = tmp_path / 'out' / 'python-text' / 'a__b.txt'
    attempts = ((1, 901, 1, 'failed'), (2, 902, 124, 'timed out'), (3, 903, 137, 'was capped'), (4, 904, 0, 'passed'))
    for attempt, job_id, status, said in attempts:
        log = _make_log(tmp_path / f'fixture-{attempt}.log', [f'attempt {attempt} {said}', 'COMPUTE_S 1.000'])
        _run_job(tmp_path, project, 'python', log, status=status, attempt=attempt, job=job_id)
        assert text.read_text() == f'attempt {attempt} {said}\nCOMPUTE_S 1.000\n'
    assert sorted(path.name for path in text.parent.iterdir()) == ['a__b.txt']


def test_a_run_with_no_verdict_publishes_no_terminal_output(tmp_path: Path, project: Path) -> None:
    """A step that never started says nothing of the example, so nothing is published as the example's text."""
    log = _make_log(tmp_path / 'fixture.log', ['what the step printed'])
    leaves = {'STUB_STARTED': '0', 'STUB_PEAK': '0'}
    job, _ = _run_job(tmp_path, project, 'python', log, status=1, extra_environment=leaves)
    assert job.row[0] == 'HARNESS', job.row
    assert not (tmp_path / 'out' / 'python-text').exists()


# ---------------------------------------------------- what the step is given ---


@pytest.mark.parametrize(
    ('side', 'expected'),
    [('matlab', list(WATCHDOGS)), ('python', [])],
    ids=['a MATLAB side passes the watchdogs', 'a Python side passes none'],
)
def test_run_capped_is_given_the_watchdogs_on_a_matlab_side(
    tmp_path: Path, project: Path, side: str, expected: list[str]
) -> None:
    """After run_capped.py's own options and before the command: the log, the two patterns and their times."""
    log = _make_log(tmp_path / 'fixture.log', ['MATLAB_RELEASE R2025b', 'EXAMPLE_EXIT 0', 'COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, side, log)
    arguments = job.srun_arguments
    assert arguments is not None
    between = arguments[arguments.index('--started-file') + 2 : arguments.index('--')]
    wanted = [str(job.log) if word == '<LOG>' else word for word in expected]
    assert between == wanted, f'run_capped.py was given {between}'


@pytest.mark.parametrize('side', ['python', 'matlab'])
def test_python_output_is_unbuffered(tmp_path: Path, project: Path, side: str) -> None:
    """The step's environment carries PYTHONUNBUFFERED=1, so that a killed run's last output reaches the log."""
    log = _make_log(tmp_path / 'fixture.log', ['MATLAB_RELEASE R2025b', 'COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, side, log)
    assert job.srun_environment is not None
    assert job.srun_environment.get('PYTHONUNBUFFERED') == '1'


#: (case, the job's memory variables, CPUs, the step's --mem in MiB)
MEMORIES = (
    ('the default 5300 MB a CPU, one CPU', {'SLURM_MEM_PER_CPU': '5300'}, 1, 5300),
    ('5300 MB a CPU, two CPUs', {'SLURM_MEM_PER_CPU': '5300'}, 2, 10600),
    ('a --mem of 8000 MB, one CPU', {'SLURM_MEM_PER_NODE': '8000'}, 1, 8000),
    ('a --mem of 8000 MB, two CPUs', {'SLURM_MEM_PER_NODE': '8000'}, 2, 8000),
    ('a top rung of 48 CPUs at 5000 MB each', {'SLURM_MEM_PER_CPU': '5000'}, 48, 240000),
)


@pytest.mark.parametrize(
    ('memory', 'cpus', 'expected_mib'), [case[1:] for case in MEMORIES], ids=[case[0] for case in MEMORIES]
)
def test_the_step_is_given_the_jobs_memory(
    tmp_path: Path, project: Path, memory: dict[str, str], cpus: int, expected_mib: int
) -> None:
    """srun's --mem is the job's memory, and run_capped.py's summed-RSS limit twice that in GiB."""
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, 'python', log, cpus=cpus, memory=memory)
    arguments = job.srun_arguments
    assert arguments is not None
    assert f'--mem={expected_mib}M' in arguments, [word for word in arguments if word.startswith('--mem')]
    assert float(arguments[arguments.index('--limit-gb') + 1]) == pytest.approx(2 * expected_mib / 1024, abs=1e-6)


def test_a_job_that_names_no_memory_runs_nothing(tmp_path: Path, project: Path) -> None:
    """--mem=0 names no amount: HARNESS (memory), with srun never called, and the reason kept as launch.err."""
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, 'python', log, memory={'SLURM_MEM_PER_NODE': '0'})
    assert job.row[0] == 'HARNESS' and job.row[12] == 'memory', job.row
    assert job.srun_arguments is None, 'the example ran'
    where = f'errors/{FLAT}.a1.{JOB}.launch.err'
    assert where in job.kept, f'no log kept at {where}; kept {sorted(job.kept)}'
    kept = job.kept[where].read_text()
    assert 'no memory to give the step' in kept and "SLURM_MEM_PER_NODE='0'" in kept, kept


# ------------------------------------------------------------ the checkout ---


def _change_src(project: Path) -> None:
    """An edit to the example's source, left uncommitted."""
    (project / 'src' / 'spintropy' / 'examples' / 'a' / 'b.py').write_text('print("changed")\n')


#: (case, what is done to the project after oneoff.conf names its commit, SRC_CHECK, field 1, field 13 or None)
CHECKOUTS = (
    ('src/ as committed', 'nothing', '', 'PASS', None),
    ('an uncommitted change under src/', 'edit', '', 'HARNESS', 'src'),
    ('a commit that changed src/', 'commit-src', '', 'HARNESS', 'src'),
    ('a commit outside src/', 'commit-other', '', 'PASS', None),
    ('an uncommitted change under SRC_CHECK=0', 'edit', "SRC_CHECK='0'\n", 'PASS', None),
)


@pytest.mark.parametrize(
    ('change', 'conf_extra', 'status', 'reason'), [case[1:] for case in CHECKOUTS], ids=[case[0] for case in CHECKOUTS]
)
def test_a_job_that_starts_off_the_sweeps_commit_runs_nothing(
    tmp_path: Path, project: Path, change: str, conf_extra: str, status: str, reason: str | None
) -> None:
    """src/ is read when the job starts: unless it is the commit oneoff.conf names, the job books HARNESS (src)."""
    # oneoff.conf names the project's commit before anything changes
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    commit = _git(project, 'rev-parse', '--short', 'HEAD')
    rundir = tmp_path / 'rundir'
    rundir.mkdir()
    (rundir / 'oneoff.conf').write_text(
        f"COMMIT='{commit}'\nMIRROR_HEAD='-'\nOUTPUT_ROOT='{tmp_path / 'out'}'\n"
        f"TEMPLATE='{tmp_path / 'template'}'\nTABLES='0'\n{conf_extra}"
    )

    # The change, then the job
    if change in ('edit', 'commit-src'):
        _change_src(project)
    if change == 'commit-src':
        _git(project, 'commit', '-q', '-am', 'a change to src/')
    if change == 'commit-other':
        (project / 'notes.md').write_text('a note\n')
        _git(project, 'add', 'notes.md')
        _git(project, 'commit', '-q', '-m', 'a note')
    job, _ = _run_job(tmp_path, project, 'python', log)

    assert job.row[0] == status, f'{job.row}; the job said:\n{job.output[-2000:]}'
    head = _git(project, 'rev-parse', '--short', 'HEAD')
    assert job.facts.get('commit_start') == head, job.facts
    assert job.facts.get('src_dirty_start') == ('1' if change == 'edit' else '0'), job.facts
    assert job.facts.get('src_check') == ('0' if conf_extra else '1'), job.facts
    if reason is None:
        assert job.srun_arguments is not None, 'the example never ran'
    else:
        assert job.row[12] == reason, job.row
        assert job.srun_arguments is None, 'the example ran on a src/ the sweep did not start at'
        assert f'errors/{FLAT}.a1.{JOB}.launch.err' in job.kept, sorted(job.kept)


def test_a_checkout_git_cannot_read_runs_nothing(tmp_path: Path, project: Path) -> None:
    """With no repository to read, src/ cannot be shown to be the sweep's: HARNESS (src), and src_dirty_start '?'."""
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    rundir = tmp_path / 'rundir'
    rundir.mkdir()
    (rundir / 'oneoff.conf').write_text(
        f"COMMIT='{_git(project, 'rev-parse', '--short', 'HEAD')}'\nMIRROR_HEAD='-'\n"
        f"OUTPUT_ROOT='{tmp_path / 'out'}'\nTEMPLATE='{tmp_path / 'template'}'\nTABLES='0'\n"
    )
    (project / '.git').rename(tmp_path / 'git-moved-aside')
    job, _ = _run_job(tmp_path, project, 'python', log)
    assert job.row[0] == 'HARNESS' and job.row[12] == 'src', job.row
    assert job.facts.get('src_dirty_start') == '?', job.facts
    assert job.srun_arguments is None, 'the example ran on a checkout git could not read'


def test_an_src_check_in_the_jobs_environment_does_not_turn_the_check_off(tmp_path: Path, project: Path) -> None:
    """SRC_CHECK=0 inherited from the shell that submitted the job, as sbatch
    hands it on, is not oneoff.conf's: an uncommitted change under src/ still
    books HARNESS (src), the example never runs, and the fragment says
    src_check=1."""
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    _change_src(project)
    job, _ = _run_job(tmp_path, project, 'python', log, extra_environment={'SRC_CHECK': '0'})
    assert job.row[0] == 'HARNESS' and job.row[12] == 'src', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert job.facts.get('src_check') == '1', job.facts
    assert job.srun_arguments is None, 'the example ran on a src/ the sweep did not start at'


# -------------------------------------------------- the repository watched ---


def _package_checkout(tmp_path: Path) -> Path:
    """A second git repository, standing for the package checkout that a
    harness of its own links at src/: a file under src/ and one outside it,
    committed."""
    package = tmp_path / 'package'
    (package / 'src' / 'spintropy').mkdir(parents=True)
    (package / 'src' / 'spintropy' / 'module.py').write_text('value = 1\n')
    (package / 'README').write_text('the package\n')
    _git(package, 'init', '-q')
    _git(package, 'add', '-A')
    _git(package, 'commit', '-q', '-m', 'the package')
    return package


#: (case, what is done after oneoff.conf names the package's commit, field 1, field 13 or None)
WATCHED_CHANGES = (
    ('both as committed', 'nothing', 'PASS', None),
    ('an uncommitted change under its src/', 'edit-package', 'HARNESS', 'src'),
    ('a commit that changed its src/', 'commit-package', 'HARNESS', 'src'),
    ("an uncommitted change under the harness's src/", 'edit-project', 'PASS', None),
    ("a commit that changed the harness's src/", 'commit-project', 'PASS', None),
)


@pytest.mark.parametrize(
    ('change', 'status', 'reason'), [case[1:] for case in WATCHED_CHANGES], ids=[case[0] for case in WATCHED_CHANGES]
)
def test_a_conf_that_names_spintropy_repo_watches_that_repositorys_src(
    tmp_path: Path, project: Path, change: str, status: str, reason: str | None
) -> None:
    """With a SPINTROPY_REPO line in oneoff.conf the job reads src/ in that
    repository, not in the one it was submitted from: a change there books
    HARNESS (src), a change under the harness's own src/ runs the example, and
    the fragment's commits and counts are that repository's."""
    package = _package_checkout(tmp_path)
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    rundir = tmp_path / 'rundir'
    rundir.mkdir()
    (rundir / 'oneoff.conf').write_text(
        f"COMMIT='{_git(package, 'rev-parse', '--short', 'HEAD')}'\nMIRROR_HEAD='-'\n"
        f"OUTPUT_ROOT='{tmp_path / 'out'}'\nTEMPLATE='{tmp_path / 'template'}'\nTABLES='0'\n"
        f"SPINTROPY_REPO='{package}'\nHARNESS_COMMIT='{_git(project, 'rev-parse', '--short', 'HEAD')}'\n"
    )

    # The change, in the package or in the harness, then the job
    if change.endswith('-package'):
        (package / 'src' / 'spintropy' / 'module.py').write_text('value = 2\n')
        if change == 'commit-package':
            _git(package, 'commit', '-q', '-am', 'a change to its src/')
    if change.endswith('-project'):
        _change_src(project)
        if change == 'commit-project':
            _git(project, 'commit', '-q', '-am', "a change to the harness's src/")
    job, _ = _run_job(tmp_path, project, 'python', log)

    assert job.row[0] == status, f'{job.row}; the job said:\n{job.output[-2000:]}'
    package_head = _git(package, 'rev-parse', '--short', 'HEAD')
    assert (job.facts.get('commit_start'), job.facts.get('commit')) == (package_head, package_head), job.facts
    dirty = '1' if change == 'edit-package' else '0'
    assert (job.facts.get('src_dirty_start'), job.facts.get('src_dirty')) == (dirty, dirty), job.facts
    assert f'src/ of {package}' in job.output, job.output[-2000:]
    if reason is None:
        assert job.srun_arguments is not None, 'the example never ran'
    else:
        assert job.row[12] == reason, job.row
        assert job.srun_arguments is None, 'the example ran on a src/ the sweep did not start at'
        assert f'errors/{FLAT}.a1.{JOB}.launch.err' in job.kept, sorted(job.kept)


def test_a_spintropy_repo_in_the_jobs_environment_names_nothing(tmp_path: Path, project: Path) -> None:
    """SPINTROPY_REPO inherited from the shell that submitted the job, as sbatch
    hands it on, is not oneoff.conf's: with no such line in the conf the job
    reads the src/ of the repository it was submitted from, so a change under
    the other repository's src/ still runs the example, and the fragment's
    commit is the harness's."""
    package = _package_checkout(tmp_path)
    (package / 'src' / 'spintropy' / 'module.py').write_text('value = 2\n')
    log = _make_log(tmp_path / 'fixture.log', ['COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, 'python', log, extra_environment={'SPINTROPY_REPO': str(package)})
    assert job.row[0] == 'PASS', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert job.facts.get('commit_start') == _git(project, 'rev-parse', '--short', 'HEAD'), job.facts
    assert job.facts.get('src_dirty_start') == '0', job.facts
    assert 'src/ of' not in job.output, job.output[-2000:]


# ---------------------------------------------- the kept log, byte for byte ---

#: What is kept from each end of a log over the cap: half the cap.
HALF_CAP_BYTES = CAP_BYTES // 2

#: (case, the log's size in bytes, the job's exit status, where its log is kept)
KEPT_SIZES = (
    ('one byte under the cap, a PASS', CAP_BYTES - 1, 0, f'logs/{FLAT}.a1.{JOB}.log'),
    ('exactly the cap, a PASS', CAP_BYTES, 0, f'logs/{FLAT}.a1.{JOB}.log'),
    ('one byte over the cap, a FAIL', CAP_BYTES + 1, 1, f'errors/{FLAT}.a1.{JOB}.err'),
    ('three MiB and seven bytes, a FAIL', 3 * CAP_BYTES + 7, 1, f'errors/{FLAT}.a1.{JOB}.err'),
)


def _make_binary_log(path: Path, size: int) -> bytes:
    """A log of exactly size bytes, written to path and returned.

    It holds what a killed run can leave, carriage-return progress, bytes that
    are not UTF-8 and a NUL, and it does not end with a newline. Its lines are
    numbered, so no stretch of it repeats, and a copy taken from the wrong
    offset cannot equal the right one.
    """
    line = b'%08d progress\r\xff\xfe\x00 done\n'
    text = b''.join(line % number for number in range(size // len(line % 0) + 2))[:size]
    if text.endswith(b'\n'):
        text = text[:-1] + b'.'
    path.write_bytes(text)
    return text


@pytest.mark.parametrize(
    ('size', 'status', 'where'), [case[1:] for case in KEPT_SIZES], ids=[case[0] for case in KEPT_SIZES]
)
def test_a_kept_log_is_the_log_itself_or_its_own_head_and_tail(
    tmp_path: Path, project: Path, size: int, status: int, where: str
) -> None:
    """Up to the cap the kept log is the log, byte for byte; over it, the log's
    first and last half MiB, byte for byte, with one line between them whose
    numbers account for every byte left out."""
    log_path = tmp_path / 'fixture.log'
    log_bytes = _make_binary_log(log_path, size)
    job, _ = _run_job(tmp_path, project, 'python', log_path, status=status)
    assert where in job.kept, f'no log kept at {where}; kept {sorted(job.kept)}'
    kept = job.kept[where].read_bytes()

    # A log no larger than the cap is kept whole
    if size <= CAP_BYTES:
        assert kept == log_bytes, f'a log of {size} bytes was kept as {len(kept)} bytes that are not the log'
        return

    # A larger one keeps its own two ends, and one line between them
    assert kept[:HALF_CAP_BYTES] == log_bytes[:HALF_CAP_BYTES], "the kept head is not the log's first half MiB"
    assert kept[-HALF_CAP_BYTES:] == log_bytes[-HALF_CAP_BYTES:], "the kept tail is not the log's last half MiB"
    cut = kept[HALF_CAP_BYTES:-HALF_CAP_BYTES]
    assert cut.startswith(b'\n') and cut.endswith(b'\n') and cut.count(b'\n') == 2, (
        f'the cut is not marked by one line of its own: {cut!r}'
    )

    # The line's numbers, the log's own path aside: the bytes left out and the log's size
    numbers = [int(word) for word in re.findall(rb'[0-9]+', cut.replace(str(job.log).encode(), b''))]
    assert size - 2 * HALF_CAP_BYTES in numbers and size in numbers, (
        f'the cut line {cut!r} does not say that {size - 2 * HALF_CAP_BYTES} of the {size} bytes were left out'
    )


# -------------------------------------- the watchdogs, through run_capped.py ---

#: A stand-in for srun that runs the real run_capped.py on the options and the
#: command the job gave the step, as the step would, with three changes so that
#: a test takes seconds: --scan proc for --scan cgroup, since no step's cgroup
#: is there to read, and the start deadline and the exit grace the test chooses
#: in place of the job's. It leaves the stats line scope_exec.sh would, and a
#: capture in the job's capture directory.
SRUN_REAL_RUN_CAPPED = r"""#!/bin/bash
printf '%s\n' "$@" > "$STUB_RECORD/srun.args"
printf '%s\n' "$STUB_STATS_LINE" > "$SCOPE_STATS_FILE"
mkdir -p "$NAISS_TMP/oneoff-$SLURM_JOB_ID/capture"
echo capture > "$NAISS_TMP/oneoff-$SLURM_JOB_ID/capture/a__b.npz"
arguments=("$@")
# run_capped.py's options begin after scope_exec.sh, the interpreter and run_capped.py
for ((k = 0; k < ${#arguments[@]}; k++)); do
    [ "${arguments[k]##*/}" = "scope_exec.sh" ] && break
done
k=$((k + 3))
options=()
while [ "$k" -lt "${#arguments[@]}" ]; do
    case "${arguments[k]}" in
        --) options+=("${arguments[@]:k}"); break ;;
        --scan) options+=(--scan proc); k=$((k + 2)) ;;
        --start-deadline) options+=(--start-deadline "$STUB_START_DEADLINE"); k=$((k + 2)) ;;
        --exit-grace) options+=(--exit-grace "$STUB_EXIT_GRACE"); k=$((k + 2)) ;;
        *) options+=("${arguments[k]}"); k=$((k + 1)) ;;
    esac
done
exec "$STUB_PYTHON" "$STUB_RUN_CAPPED" "${options[@]}"
"""

#: A MATLAB that never starts: it prints nothing, and would exit 0 by itself after STUB_MATLAB_SECONDS.
QUIET_MATLAB = '#!/bin/bash\nsleep "$STUB_MATLAB_SECONDS"\nexit 0\n'

#: A MATLAB that hangs at exit: the lines run_example.m ends with, then no exit for STUB_MATLAB_SECONDS.
HANGING_MATLAB = (
    '#!/bin/bash\n'
    "printf 'MATLAB_RELEASE R2025b\\nSPINACH_RELEASE_SHIM 1\\n\\nEXAMPLE_EXIT 0\\nCOMPUTE_S 1.250\\n'\n"
    'sleep "$STUB_MATLAB_SECONDS"\n'
    'exit 0\n'
)

#: The start deadline and the exit grace run_capped.py is given, in seconds, and how long a stand-in MATLAB lasts.
SHORT_DEADLINE_S = 2
STAND_IN_SECONDS = 40

#: The task's timeout in these tests: well past the watchdogs, well short of the stand-ins.
WATCHED_TIMEOUT_S = 20


def _run_watched_matlab(tmp_path: Path, project: Path, matlab: str) -> Job:
    """Run a MATLAB side whose step is the real run_capped.py around the given stand-in MATLAB."""
    _write_executable(tmp_path / 'stub-bin' / 'srun', SRUN_REAL_RUN_CAPPED)
    _write_executable(tmp_path / 'stub-bin' / 'matlab', matlab)
    log = _make_log(tmp_path / 'fixture.log', ['the stand-in MATLAB writes its own output'])
    job, _ = _run_job(
        tmp_path,
        project,
        'matlab',
        log,
        timeout_s=WATCHED_TIMEOUT_S,
        extra_environment={
            'STUB_PYTHON': sys.executable,
            'STUB_RUN_CAPPED': str(RUN_CAPPED),
            'STUB_START_DEADLINE': str(SHORT_DEADLINE_S),
            'STUB_EXIT_GRACE': str(SHORT_DEADLINE_S),
            'STUB_MATLAB_SECONDS': str(STAND_IN_SECONDS),
        },
    )
    return job


def test_a_matlab_that_never_prints_its_release_is_harness_through_run_capped(tmp_path: Path, project: Path) -> None:
    """The real run_capped.py, given the job's watchdog options, kills a MATLAB
    that prints no MATLAB_RELEASE line by the deadline, and its no-verdict exit
    reaches the row as HARNESS (no-verdict): no capture is published, the log
    is kept, and the side is run again."""
    job = _run_watched_matlab(tmp_path, project, QUIET_MATLAB)
    assert job.row[0] == 'HARNESS' and job.row[12] == 'no-verdict', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert float(job.row[3]) < STAND_IN_SECONDS / 2, f'the stand-in was not stopped at the deadline: {job.row}'
    assert job.published == [], f'a run with no verdict published {job.published}'
    assert f'errors/{FLAT}.a1.{JOB}.launch.err' in job.kept, sorted(job.kept)


def test_a_matlab_that_hangs_after_compute_s_is_judged_by_its_stated_exit(tmp_path: Path, project: Path) -> None:
    """The real run_capped.py, given the job's watchdog options, stops a MATLAB
    still running after its COMPUTE_S line and gives the status it stated, so
    the row is its PASS, read whole, with its capture published, and not a
    TIMEOUT that withholds it."""
    job = _run_watched_matlab(tmp_path, project, HANGING_MATLAB)
    assert job.row[0] == 'PASS', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert float(job.row[3]) < WATCHED_TIMEOUT_S, f'the stand-in was not stopped after its grace: {job.row}'
    assert job.row[6] == '1.250' and job.row[12] == 'R2025b+shim', job.row
    assert job.published == ['a__b.npz'], f'published {job.published}'


# ----------------------------------------- a step SLURM refused, and the library ---

#: A stand-in for an srun that SLURM refuses: it says why on stderr, as srun
#: does, and leaves no started marker, no peak file and no stats line.
SRUN_REFUSED = r"""#!/bin/bash
printf '%s\n' "$@" > "$STUB_RECORD/srun.args"
echo "srun: error: Unable to create step for job $SLURM_JOB_ID: Memory required by task is not available" >&2
exit 1
"""


def test_a_step_slurm_refused_keeps_the_reason_srun_gave(tmp_path: Path, project: Path) -> None:
    """A refused step prints only srun's own error, on stderr, and that line,
    which is the one record of why the example never started, is what the
    attempt keeps as launch.err; the row is HARNESS launched=0 with srun's exit."""
    _write_executable(tmp_path / 'stub-bin' / 'srun', SRUN_REFUSED)
    log = _make_log(tmp_path / 'fixture.log', ['never printed: the refused srun prints no log'])
    job, _ = _run_job(tmp_path, project, 'python', log)
    assert job.row[0] == 'HARNESS' and job.row[12] == 'launched=0', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert job.row[2] == '1', job.row
    where = f'errors/{FLAT}.a1.{JOB}.launch.err'
    assert where in job.kept, f'no log kept at {where}; kept {sorted(job.kept)}'
    expected = f'srun: error: Unable to create step for job {JOB}: Memory required by task is not available\n'
    assert job.kept[where].read_text() == expected, job.kept[where].read_text()
    assert job.published == [], f'a refused step published {job.published}'


def _library_answers(tmp_path: Path, log: Path) -> tuple[str, str]:
    """oneoff_compute_s and oneoff_release on the log, sourced from SOURCE's oneoff_job.sh in a bare bash."""
    library = SOURCE / 'scripts' / 'lib' / 'oneoff_job.sh'
    assert library.is_file(), f'no {library}'
    finished = subprocess.run(
        ['bash', '-c', '. "$1" && oneoff_compute_s "$2" && oneoff_release "$2"', 'library', str(library), str(log)],
        cwd=tmp_path,
        env=_clean_environment(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, finished.stderr
    compute_s, release = finished.stdout.splitlines()
    return compute_s, release


def _python_answers(log_bytes: bytes) -> tuple[str, str]:
    """What the two functions must print, read from the log's bytes by Python's own regular expressions."""
    times = re.findall(rb'COMPUTE_S ([0-9]+\.[0-9]+)', log_bytes)
    releases = re.findall(rb'^MATLAB_RELEASE (R[0-9]{4}[ab])$', log_bytes, re.MULTILINE)
    compute_s = times[-1].decode() if times else '-'
    release = releases[-1].decode() if releases else '-'
    if re.search(rb'^SPINACH_RELEASE_SHIM 1$', log_bytes, re.MULTILINE):
        release += '+shim'
    return compute_s, release


#: (case, the log's bytes): logs holding NUL bytes and bytes that are not UTF-8, in every position that matters.
BINARY_LOGS = (
    (
        'a NUL on the line before each answer',
        b'MATLAB\x00 starting\nMATLAB_RELEASE R2025b\n\x00\nSPINACH_RELEASE_SHIM 1\nw\x00\nCOMPUTE_S 9.125\n',
    ),
    (
        'a NUL and invalid UTF-8 between two COMPUTE_S, the later one wins',
        b'COMPUTE_S 1.000\n\xff\xfe\x00\x00 garbage\r\nworker 2\x00COMPUTE_S 2.750\nMATLAB_RELEASE R2026a\n',
    ),
    ('a NUL and no answers at all', b'Traceback\x00 (most recent call last):\nSPINACH_RELEASE_SHIM 0\n'),
    (
        'a NUL in a log over 64 KiB, the answers at its end',
        b'progress \x00 of the grid\n' * 4000 + b'MATLAB_RELEASE R2025b\nSPINACH_RELEASE_SHIM 1\nCOMPUTE_S 33.000\n',
    ),
)


@pytest.mark.parametrize('log_bytes', [case[1] for case in BINARY_LOGS], ids=[case[0] for case in BINARY_LOGS])
def test_the_library_reads_a_binary_log_as_python_reads_it(tmp_path: Path, log_bytes: bytes) -> None:
    """oneoff_compute_s and oneoff_release, driven directly, give on a log
    holding NUL bytes exactly what Python's regular expressions read from the
    same bytes: the last COMPUTE_S anywhere on a line, the last whole
    MATLAB_RELEASE line, and +shim for a whole SPINACH_RELEASE_SHIM 1 line."""
    log = tmp_path / 'binary.log'
    log.write_bytes(log_bytes)
    assert _library_answers(tmp_path, log) == _python_answers(log_bytes)


# ------------------------------------------------------------- the GPU arm ---

#: A stand-in for nvidia-smi. It records each call. Asked for the cards' names,
#: it names one, or none and exits 6 when STUB_GPU is 0. Asked to sample with
#: STUB_SAMPLER=fails, it says why on stderr and exits 9; with
#: STUB_SAMPLER=silent, it runs and writes nothing. Otherwise it
#: writes the fixture samples and then waits to be stopped, and when it is
#: stopped it writes one more sample, the highest of all, after a moment: a
#: summary read before the sampler was stopped, or before it had ended, does
#: not hold that line.
NVIDIA_SMI_STUB = r"""#!/bin/bash
echo "$*" >> "$STUB_RECORD/nvidia-smi.calls"
case "$*" in
    *--query-gpu=name*)
        if [ "${STUB_GPU:-1}" != "1" ]; then
            echo "No devices were found"
            exit 6
        fi
        echo "Stand-in A100"
        ;;
    *--query-gpu=timestamp,utilization.gpu,memory.used*)
        if [ "${STUB_SAMPLER:-works}" = "fails" ]; then
            echo "Unable to determine the device handle for GPU0: Unknown Error" >&2
            : > "$STUB_RECORD/sampler.started"
            exit 9
        fi
        if [ "${STUB_SAMPLER:-works}" = "silent" ]; then
            exec 2>/dev/null
            echo $$ > "$STUB_RECORD/sampler.pid"
            : > "$STUB_RECORD/sampler.started"
            exec sleep 300 > /dev/null
        fi
        exec 2>/dev/null
        echo $$ > "$STUB_RECORD/sampler.pid"
        trap 'sleep 0.3; echo "2026/11/13 18:00:25.000, 99, 50000"; kill "$child" 2>/dev/null; exit 0' TERM
        cat "$STUB_GPU_SAMPLES"
        : > "$STUB_RECORD/sampler.started"
        sleep 300 > /dev/null &
        child=$!
        wait "$child"
        ;;
esac
"""

#: The samples the stand-in sampler writes: three samples, a line nvidia-smi
#: could not fill, and a line with a field missing. With the line written at
#: the stop, four samples, at most 99 % and 50000 MiB.
GPU_SAMPLES = (
    '2026/11/13 18:00:00.000, 0, 5\n'
    '2026/11/13 18:00:05.000, 87, 30123\n'
    '2026/11/13 18:00:10.000, [N/A], [N/A]\n'
    '2026/11/13 18:00:15.000, 12, 40001\n'
    '2026/11/13 18:00:20.000, 9\n'
)

#: The srun stand-in of a GPU job: it starts once the stand-in sampler has
#: written its samples, or after 10 s without one.
SRUN_STUB_AFTER_SAMPLER = SRUN_STUB.replace(
    '#!/bin/bash\n',
    '#!/bin/bash\nfor ((n = 0; n < 100; n++)); do [ -e "$STUB_RECORD/sampler.started" ] && break; sleep 0.1; done\n',
    1,
)

#: An srun stand-in that has the job script killed while its step runs, as a
#: job that reaches its time limit is: once the sampler runs, SIGTERM to the
#: job script, its parent.
SRUN_STUB_KILLS_THE_JOB = (
    '#!/bin/bash\n'
    'printf \'%s\\n\' "$@" > "$STUB_RECORD/srun.args"\n'
    'for ((n = 0; n < 100; n++)); do [ -e "$STUB_RECORD/sampler.started" ] && break; sleep 0.1; done\n'
    'kill -TERM "$PPID"\n'
    'sleep 1\n'
    'exit 0\n'
)

#: A host profile that records what the job asks of the host's environment.
RECORDING_PROFILE = (
    'host_env_setup() { echo "setup $*" >> "$STUB_RECORD/host_env.calls"; return 0; }\n'
    'host_env_teardown() { echo "teardown" >> "$STUB_RECORD/host_env.calls"; return 0; }\n'
)

#: A Python side's log on a GPU, as create() and run_example.py print it.
GPU_LOG = ['GPU initialized: Stand-in A100, 40.0 GB', 'BACKEND_AT_EXIT gpu', 'COMPUTE_S 1.000']


def _device_job(
    tmp_path: Path,
    project: Path,
    side: str,
    lines: list[str],
    *,
    device: str | None = 'gpu',
    conf_extra: str = '',
    extra_environment: dict[str, str] | None = None,
    srun: str = SRUN_STUB_AFTER_SAMPLER,
    **options: object,
) -> tuple[Job, Path]:
    """Run one job of a sweep on this device (None writes no DEVICE line, as a
    CPU sweep's conf has none) beside the stand-in nvidia-smi and under the
    recording host profile. Returns the job and its record directory, which
    holds nvidia-smi.calls, host_env.calls and sampler.pid when there were any."""
    # The stand-ins, the recording host profile and the samples the sampler writes
    _write_executable(tmp_path / 'stub-bin' / 'nvidia-smi', NVIDIA_SMI_STUB)
    _write_executable(tmp_path / 'stub-bin' / 'srun', srun)
    (project / 'scripts' / 'hosts').mkdir(parents=True, exist_ok=True)
    (project / 'scripts' / 'hosts' / 'recording.sh').write_text(RECORDING_PROFILE)
    samples = tmp_path / 'gpu-samples.fixture'
    samples.write_text(GPU_SAMPLES)
    # The sweep's oneoff.conf, with a DEVICE line unless device is None
    rundir = tmp_path / 'rundir'
    rundir.mkdir(exist_ok=True)
    (rundir / 'oneoff.conf').write_text(
        f"COMMIT='{_git(project, 'rev-parse', '--short', 'HEAD')}'\nMIRROR_HEAD='-'\n"
        f"OUTPUT_ROOT='{tmp_path / 'out'}'\nTEMPLATE='{tmp_path / 'template'}'\nTABLES='0'\n"
        + (f"DEVICE='{device}'\n" if device is not None else '')
        + conf_extra
    )
    log = _make_log(tmp_path / 'fixture.log', lines)
    job, _ = _run_job(
        tmp_path,
        project,
        side,
        log,
        extra_environment={'HOST_PROFILE': 'recording', 'STUB_GPU_SAMPLES': str(samples), **(extra_environment or {})},
        **options,
    )
    return job, tmp_path / f'record-{options.get("job", JOB)}'


def _calls(record: Path, name: str) -> list[str]:
    """The lines a stand-in recorded in this file of the record directory, or none."""
    return (record / name).read_text().splitlines() if (record / name).exists() else []


def _sampler_is_gone(record: Path) -> bool:
    """Whether the stand-in sampler has ended; one still running is killed, so that no test leaves it behind."""
    pid = int((record / 'sampler.pid').read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    return False


#: The key=value lines of every job's fragment, typed here, apart from the GPU arm's, the node's and the pool's.
CPU_FRAGMENT_KEYS = {
    'side',
    'example',
    'stage',
    'attempt',
    'cores',
    'timeout_s',
    'task',
    'job',
    'node',
    'started',
    'ended',
    'commit_start',
    'src_dirty_start',
    'src_check',
    'commit',
    'src_dirty',
    'captures',
}

#: The key=value lines a GPU job's fragment adds, and a CPU job's never holds.
GPU_KEYS = {
    'device',
    'gpu_name',
    'gpu_samples',
    'gpu_util_max',
    'gpu_peak_mib',
    'gpu_forced',
    'gpu_backend',
    'gpu_line',
}


@pytest.mark.parametrize('side', ['python', 'matlab'])
def test_a_cpu_job_has_nothing_of_the_gpu_arm(tmp_path: Path, project: Path, side: str) -> None:
    """A conf with no DEVICE line is a CPU sweep's: no GPU for the step, no GPU
    stack, nvidia-smi never called, no GPU line in the fragment, and field 13
    of a Python row `cpu` whatever the log says of a GPU."""
    lines = ['MATLAB_RELEASE R2025b', *GPU_LOG]
    job, record = _device_job(tmp_path, project, side, lines, device=None, srun=SRUN_STUB)
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.row[12] == ('cpu' if side == 'python' else 'R2025b'), job.row
    assert job.srun_arguments is not None
    assert not [word for word in job.srun_arguments if word.startswith('--gres')], job.srun_arguments
    assert _calls(record, 'nvidia-smi.calls') == []
    assert _calls(record, 'host_env.calls') == (['setup python'] if side == 'python' else ['setup matlab', 'teardown'])
    assert not GPU_KEYS & set(job.facts), sorted(job.facts)
    # The fragment's lines are the common ones, the node's two and the pool's two
    assert set(job.facts) - {'cpu_model', 'kernel', 'pool_opens', 'pool_s'} == CPU_FRAGMENT_KEYS, sorted(job.facts)


def test_only_the_conf_names_the_device(tmp_path: Path, project: Path) -> None:
    """A DEVICE=gpu inherited from the shell that submitted the job, as sbatch
    hands it on, does not make a CPU sweep's job a GPU job."""
    job, record = _device_job(
        tmp_path, project, 'python', GPU_LOG, device=None, srun=SRUN_STUB, extra_environment={'DEVICE': 'gpu'}
    )
    assert job.row[0] == 'PASS' and job.row[12] == 'cpu', job.row
    assert job.srun_arguments is not None and '--gres=gpu:1' not in job.srun_arguments
    assert _calls(record, 'nvidia-smi.calls') == []
    assert 'device' not in job.facts


def test_a_device_the_conf_misnames_runs_nothing(tmp_path: Path, project: Path) -> None:
    """A DEVICE that is neither cpu nor gpu is refused before anything runs, with no fragment."""
    job, _ = _device_job(tmp_path, project, 'python', GPU_LOG, device='gpus', srun=SRUN_STUB, fragment=False)
    assert job.returncode == 1 and "DEVICE='gpus'" in job.output, job.output[-1000:]
    assert job.srun_arguments is None


def test_a_gpu_python_job_is_given_the_gpu_and_says_what_it_saw(tmp_path: Path, project: Path) -> None:
    """The step is given one GPU, the Python side loads the GPU stack, the card
    is sampled until the step ends, and the fragment says what was seen."""
    job, record = _device_job(tmp_path, project, 'python', GPU_LOG)
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.srun_arguments is not None and '--gres=gpu:1' in job.srun_arguments, job.srun_arguments
    assert _calls(record, 'host_env.calls') == ['setup python gpu']
    assert job.srun_environment is not None and 'SPINTROPY_FORCE_GPU' not in job.srun_environment
    # The sampler's last line is written when it is stopped: the summary was read after the stop
    assert {key: job.facts.get(key) for key in sorted(GPU_KEYS)} == {
        'device': 'gpu',
        'gpu_backend': 'gpu',
        'gpu_forced': '0',
        'gpu_line': 'gpu',
        'gpu_name': 'Stand-in A100',
        'gpu_peak_mib': '50000',
        'gpu_samples': '4',
        'gpu_util_max': '99',
    }
    assert _calls(record, 'nvidia-smi.calls') == [
        '--query-gpu=name --format=csv,noheader',
        '--query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5',
    ]
    assert _sampler_is_gone(record), 'the sampler outlived the job'
    # A sampler that worked and said nothing on stderr leaves no note
    assert not [name for name in job.kept if 'gpu-sampler' in name], sorted(job.kept)


def test_a_gpu_matlab_job_needs_no_switch(tmp_path: Path, project: Path) -> None:
    """A MATLAB side of a GPU sweep is given the GPU and sampled, loads no GPU
    stack, is never forced, keeps its release in field 13, and still stops its
    X server when it ends."""
    force_list = tmp_path / 'force.txt'
    force_list.write_text(f'{EXAMPLE}\n')
    job, record = _device_job(
        tmp_path,
        project,
        'matlab',
        ['MATLAB_RELEASE R2025b', 'SPINACH_RELEASE_SHIM 1', 'COMPUTE_S 1.000'],
        conf_extra=f"FORCE_GPU_LIST='{force_list}'\n",
        extra_environment={'SPINTROPY_FORCE_GPU': '1'},
    )
    assert job.row[0] == 'PASS' and job.row[12] == 'R2025b+shim', job.output[-2000:]
    assert job.srun_arguments is not None and '--gres=gpu:1' in job.srun_arguments
    assert _calls(record, 'host_env.calls') == ['setup matlab', 'teardown']
    assert job.srun_environment is not None and 'SPINTROPY_FORCE_GPU' not in job.srun_environment
    assert job.facts.get('device') == 'gpu' and job.facts.get('gpu_forced') == '0', job.facts
    assert job.facts.get('gpu_samples') == '4' and job.facts.get('gpu_name') == 'Stand-in A100', job.facts
    assert 'gpu_backend' not in job.facts and 'gpu_line' not in job.facts, sorted(job.facts)
    assert _sampler_is_gone(record), 'the sampler outlived the job'


#: (case, the force list's lines or None for no list, SPINTROPY_FORCE_GPU as inherited, the log, forced, field 13,
#: gpu_line, gpu_backend)
FORCED = (
    ('on the list, the GPU used', [EXAMPLE], None, GPU_LOG, '1', 'gpu', 'gpu', 'gpu'),
    (
        'on the list, the GPU not to be had',
        ['c/d.py', EXAMPLE],
        None,
        ['GPU not available (no CUDA device) - running on CPU...', 'BACKEND_AT_EXIT cpu', 'COMPUTE_S 1.000'],
        '1',
        'gpu-fellback',
        'gpu-fellback',
        'cpu',
    ),
    ('on the list, and no line about the GPU', [EXAMPLE], None, ['COMPUTE_S 1.000'], '1', 'gpu-noline', 'none', '-'),
    (
        'not on the list, a hushed example that used the GPU',
        ['c/d.py', f'x/{EXAMPLE}'],
        '1',
        ['no newline hereBACKEND_AT_EXIT gpu', 'COMPUTE_S 1.000'],
        '0',
        'cpu',
        'none',
        'gpu',
    ),
    (
        'no list, and the variable inherited',
        None,
        '1',
        ['BACKEND_AT_EXIT cpu', 'COMPUTE_S 1.000'],
        '0',
        'cpu',
        'none',
        'cpu',
    ),
)


@pytest.mark.parametrize(
    ('listed', 'inherited', 'lines', 'forced', 'device', 'gpu_line', 'backend'),
    [case[1:] for case in FORCED],
    ids=[case[0] for case in FORCED],
)
def test_the_gpu_is_forced_only_for_a_python_side_on_the_list(
    tmp_path: Path,
    project: Path,
    listed: list[str] | None,
    inherited: str | None,
    lines: list[str],
    forced: str,
    device: str,
    gpu_line: str,
    backend: str,
) -> None:
    """SPINTROPY_FORCE_GPU=1 reaches the step only when the example is a whole
    line of the conf's force list, and one inherited from the submitting shell
    is unset otherwise. Field 13 is the device as oneoff_gpu_device derives it
    from the log and the force flag, and the fragment keeps the log's own words
    beside it."""
    # The conf names a force list only in the cases that have one
    conf_extra = ''
    if listed is not None:
        force_list = tmp_path / 'force.txt'
        force_list.write_text(''.join(f'{name}\n' for name in listed))
        conf_extra = f"FORCE_GPU_LIST='{force_list}'\n"
    inherit = {'SPINTROPY_FORCE_GPU': inherited} if inherited is not None else {}
    job, _ = _device_job(tmp_path, project, 'python', lines, conf_extra=conf_extra, extra_environment=inherit)
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.srun_environment is not None
    assert job.srun_environment.get('SPINTROPY_FORCE_GPU') == ('1' if forced == '1' else None)
    assert job.row[12] == device, job.row
    assert (job.facts.get('gpu_forced'), job.facts.get('gpu_line'), job.facts.get('gpu_backend')) == (
        forced,
        gpu_line,
        backend,
    ), job.facts


def test_only_the_conf_names_the_force_list(tmp_path: Path, project: Path) -> None:
    """A FORCE_GPU_LIST inherited from the submitting shell forces nothing."""
    force_list = tmp_path / 'force.txt'
    force_list.write_text(f'{EXAMPLE}\n')
    job, _ = _device_job(tmp_path, project, 'python', GPU_LOG, extra_environment={'FORCE_GPU_LIST': str(force_list)})
    assert job.facts.get('gpu_forced') == '0', job.facts
    assert job.srun_environment is not None and 'SPINTROPY_FORCE_GPU' not in job.srun_environment


def test_a_force_list_that_cannot_be_read_runs_nothing(tmp_path: Path, project: Path) -> None:
    """A conf that names a force list which is not there is refused before anything runs, with no fragment."""
    job, _ = _device_job(
        tmp_path,
        project,
        'python',
        GPU_LOG,
        conf_extra=f"FORCE_GPU_LIST='{tmp_path / 'absent.txt'}'\n",
        fragment=False,
    )
    assert job.returncode == 1 and 'cannot be read' in job.output, job.output[-1000:]
    assert job.srun_arguments is None


@pytest.mark.parametrize('side', ['python', 'matlab'])
def test_a_gpu_job_that_sees_no_gpu_runs_nothing(tmp_path: Path, project: Path, side: str) -> None:
    """HARNESS (gpu): the example never runs, nothing is sampled, and what nvidia-smi said is kept as launch.err."""
    job, record = _device_job(
        tmp_path, project, side, ['MATLAB_RELEASE R2025b', *GPU_LOG], extra_environment={'STUB_GPU': '0'}
    )
    assert job.row[0] == 'HARNESS' and job.row[12] == 'gpu', f'{job.row}; the job said:\n{job.output[-2000:]}'
    assert job.srun_arguments is None, 'the example ran in a job that saw no GPU'
    assert _calls(record, 'nvidia-smi.calls') == ['--query-gpu=name --format=csv,noheader']
    assert job.facts.get('device') == 'gpu' and job.facts.get('gpu_name') == '', job.facts
    assert job.facts.get('gpu_samples') == '0', job.facts
    where = f'errors/{FLAT}.a1.{JOB}.launch.err'
    assert where in job.kept, sorted(job.kept)
    assert 'No devices were found' in job.kept[where].read_text(), job.kept[where].read_text()
    assert job.published == []


def test_a_matlab_side_with_no_pair_needs_no_gpu(tmp_path: Path, project: Path) -> None:
    """NOPAIR is settled before the card is asked for: a side with no .m is NOPAIR in a job that sees no GPU."""
    (project / 'Spinach-main-live' / 'examples' / 'a' / 'b.m').unlink()
    job, record = _device_job(tmp_path, project, 'matlab', ['unused'], extra_environment={'STUB_GPU': '0'})
    assert job.row[0] == 'NOPAIR', job.row
    assert _calls(record, 'nvidia-smi.calls') == []
    assert job.facts.get('device') == 'gpu', job.facts


def test_a_killed_gpu_job_leaves_no_sampler(tmp_path: Path, project: Path) -> None:
    """A job script that SIGTERM ends while its step runs, as at a time limit,
    stops the sampler on its way out: the EXIT trap."""
    job, record = _device_job(tmp_path, project, 'python', GPU_LOG, srun=SRUN_STUB_KILLS_THE_JOB, fragment=False)
    assert job.returncode == -signal.SIGTERM, f'{job.returncode}; the job said:\n{job.output[-2000:]}'
    assert _sampler_is_gone(record), 'the sampler outlived a killed job script'


#: (case, the sampler's file or None for no file, the summary)
SUMMARIES = (
    ('the fixture', GPU_SAMPLES, '3 87 40001'),
    ('one sample', '2026/11/13 18:00:00.000, 100, 81920\n', '1 100 81920'),
    ('a last line cut short', '2026/11/13 18:00:00.000, 40, 700\n2026/11/13 18:00:05.000, 9', '1 40 700'),
    ('an idle card', '2026/11/13 18:00:00.000, 0, 0\n2026/11/13 18:00:05.000, 0, 0\n', '2 0 0'),
    ('no sample in it', '2026/11/13 18:00:00.000, [N/A], [N/A]\n', '0'),
    ('an empty file', '', '0'),
    ('no file', None, '0'),
)


def _library(tmp_path: Path, call: str, *arguments: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
    """One function of SOURCE's oneoff_job.sh, called in a bare bash, on this PATH when one is given."""
    library = SOURCE / 'scripts' / 'lib' / 'oneoff_job.sh'
    environment = _clean_environment()
    if path is not None:
        environment['PATH'] = path
    return subprocess.run(
        [shutil.which('bash') or 'bash', '-c', f'. "$1" && shift && {call} "$@"', 'library', str(library), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(('samples', 'expected'), [case[1:] for case in SUMMARIES], ids=[case[0] for case in SUMMARIES])
def test_the_sampler_summary_counts_whole_samples(tmp_path: Path, samples: str | None, expected: str) -> None:
    """oneoff_gpu_summary reads a file: its samples, the highest utilisation
    and the highest memory in use; a line nvidia-smi could not fill, and one
    cut short, are not samples."""
    path = tmp_path / 'samples.csv'
    if samples is not None:
        path.write_text(samples)
    finished = _library(tmp_path, 'oneoff_gpu_summary', str(path))
    assert finished.returncode == 0 and finished.stdout == expected + '\n', finished.stdout + finished.stderr


def test_a_host_with_no_nvidia_smi_names_no_gpu(tmp_path: Path) -> None:
    """oneoff_gpu_name fails, saying why, where nvidia-smi is not installed."""
    empty = tmp_path / 'empty-bin'
    empty.mkdir()
    finished = _library(tmp_path, 'oneoff_gpu_name', path=str(empty))
    assert finished.returncode == 1 and finished.stdout == '', finished.stdout
    assert 'names no GPU' in finished.stderr and 'exit 127' in finished.stderr, finished.stderr


# --------------------------------------------- a sampler that gives no sample ---

#: (case, STUB_SAMPLER, the status the sampler ended with, what its note must hold)
NO_SAMPLES = (
    ('a sampler that fails', 'fails', '9', 'Unable to determine the device handle'),
    ('a sampler that writes nothing', 'silent', '143', 'gave 0 sample(s)'),
)


@pytest.mark.parametrize(
    ('mode', 'status', 'noted'), [case[1:] for case in NO_SAMPLES], ids=[case[0] for case in NO_SAMPLES]
)
def test_a_sampler_that_gives_no_sample_changes_nothing_but_the_record(
    tmp_path: Path, project: Path, mode: str, status: str, noted: str
) -> None:
    """Whether the job's shell sees the card while the step holds it is not
    measured, so a sampler that fails or writes nothing is no fault of the
    example: the job ends 0 with the example's own verdict and its capture,
    the fragment says gpu_samples=0 with no utilisation and no memory, and
    what the sampler said is kept beside the attempt's logs."""
    job, record = _device_job(tmp_path, project, 'python', GPU_LOG, extra_environment={'STUB_SAMPLER': mode})
    assert job.returncode == 0 and job.row[0] == 'PASS' and job.row[12] == 'gpu', job.output[-2000:]
    assert job.published == ['a__b.npz']
    assert (job.facts.get('gpu_samples'), job.facts.get('gpu_util_max'), job.facts.get('gpu_peak_mib')) == ('0', '', '')
    assert job.facts.get('gpu_name') == 'Stand-in A100' and job.facts.get('gpu_backend') == 'gpu', job.facts
    where = f'errors/{FLAT}.a1.{JOB}.gpu-sampler.err'
    assert where in job.kept, sorted(job.kept)
    kept = job.kept[where].read_text()
    assert noted in kept and f'ended with status {status} ' in kept, kept
    if mode == 'silent':
        assert _sampler_is_gone(record), 'the sampler outlived the job'


# ------------------------------------------------------------------ the node ---

#: A stand-in lscpu, whose model name has blanks around it; with STUB_LSCPU=0 it fails and prints nothing.
LSCPU_STUB = (
    '#!/bin/bash\n'
    '[ "${STUB_LSCPU:-1}" = "1" ] || exit 1\n'
    "printf 'Architecture:        x86_64\\nModel name:          Stand-in CPU 7413 24-Core  \\nStepping:   1\\n'\n"
)


@pytest.mark.parametrize('device', [None, 'gpu'], ids=['cpu', 'gpu'])
@pytest.mark.parametrize('lscpu', ['1', '0'], ids=['lscpu-answers', 'lscpu-fails'])
def test_every_job_says_its_nodes_cpu_and_kernel(tmp_path: Path, project: Path, device: str | None, lscpu: str) -> None:
    """A job of either device writes cpu_model, the trimmed Model name of
    lscpu, and kernel, uname -r, after `captures`; an lscpu that fails writes
    "-" and the job goes on to its verdict. A CPU job's fragment ends with
    them and the pool's two lines."""
    # Stand-ins for lscpu, and for uname -r alone
    real_uname = shutil.which('uname')
    _write_executable(tmp_path / 'stub-bin' / 'lscpu', LSCPU_STUB)
    _write_executable(
        tmp_path / 'stub-bin' / 'uname',
        f'#!/bin/bash\nif [ "$1" = "-r" ]; then echo "9.9.9-stand-in.x86_64"; else exec {real_uname} "$@"; fi\n',
    )
    job, _ = _device_job(
        tmp_path,
        project,
        'python',
        GPU_LOG,
        device=device,
        srun=SRUN_STUB if device is None else SRUN_STUB_AFTER_SAMPLER,
        extra_environment={'STUB_LSCPU': lscpu},
    )
    assert job.row[0] == 'PASS', job.output[-2000:]
    assert job.facts.get('cpu_model') == ('Stand-in CPU 7413 24-Core' if lscpu == '1' else '-'), job.facts
    assert job.facts.get('kernel') == '9.9.9-stand-in.x86_64', job.facts
    keys = list(job.facts)
    assert keys[keys.index('captures') + 1 : keys.index('captures') + 3] == ['cpu_model', 'kernel'], keys
    if device is None:
        assert keys[-3:] == ['kernel', 'pool_opens', 'pool_s'], keys


def test_a_host_with_no_lscpu_and_no_uname_reads_a_dash(tmp_path: Path) -> None:
    """oneoff_cpu_model and oneoff_kernel print "-", and succeed, where neither tool is installed."""
    empty = tmp_path / 'empty-bin'
    empty.mkdir()
    for call in ('oneoff_cpu_model', 'oneoff_kernel'):
        finished = _library(tmp_path, call, path=str(empty))
        assert (finished.returncode, finished.stdout) == (0, '-\n'), finished.stdout + finished.stderr


# ------------------------------------------------------------------ the pool ---

#: The lines both sides' fixture logs end with: a MATLAB release, a verdict and a body time.
POOL_LOG_END = ['MATLAB_RELEASE R2025b', 'EXAMPLE_EXIT 0', 'COMPUTE_S 20.000']

#: (case, the log's lines before POOL_LOG_END, pool_opens, pool_s)
POOL_LOGS = (
    ('one opening', ['starting', 'SPINTROPY_POOL_OPEN_S=12.345', 'working'], '1', '12.345'),
    (
        'several openings',
        ['SPINTROPY_POOL_OPEN_S=12.345', 'working', 'SPINTROPY_POOL_OPEN_S=0.500', 'SPINTROPY_POOL_OPEN_S=3.005'],
        '3',
        '15.850',
    ),
    ('no opening', ['starting', 'working'], '0', '-'),
    ('after a worker line with no newline', ['worker 3: 50% of the gridSPINTROPY_POOL_OPEN_S=2.250'], '1', '2.250'),
    ('a value that is no number', ['SPINTROPY_POOL_OPEN_S=soon'], '1', '-'),
    ('a line cut short', ['SPINTROPY_POOL_OPEN_S=1.000', 'SPINTROPY_POOL_OPEN_S=12.'], '2', '-'),
    ('a line with no value', ['SPINTROPY_POOL_OPEN_S=1.000', 'SPINTROPY_POOL_OPEN_S='], '2', '-'),
    ('two run together', ['SPINTROPY_POOL_OPEN_S=1.000SPINTROPY_POOL_OPEN_S=2.000'], '1', '-'),
)


@pytest.mark.parametrize('side', ['python', 'matlab'])
@pytest.mark.parametrize(
    ('lines', 'opens', 'seconds'), [case[1:] for case in POOL_LOGS], ids=[case[0] for case in POOL_LOGS]
)
def test_a_fragment_says_the_pools_the_run_opened(
    tmp_path: Path, project: Path, side: str, lines: list[str], opens: str, seconds: str
) -> None:
    """pool_opens counts the log's SPINTROPY_POOL_OPEN_S lines and pool_s is
    their sum to three decimals, "-" with none or with one that is no number;
    whatever they say, the row, the capture and the job's exit are those of
    the same log without them."""
    log = _make_log(tmp_path / 'fixture.log', [*lines, *POOL_LOG_END])
    job, _ = _run_job(tmp_path, project, side, log)
    assert (job.facts.get('pool_opens'), job.facts.get('pool_s')) == (opens, seconds), job.facts
    keys = list(job.facts)
    assert keys[keys.index('kernel') + 1 : keys.index('kernel') + 3] == ['pool_opens', 'pool_s'], keys
    # The verdict's own facts, typed here: the stand-in step's status, time, peak and capture
    assert job.returncode == 0, job.output[-2000:]
    assert job.row[:3] == ['PASS', EXAMPLE, '0'] and job.row[6] == '20.000', job.row
    assert job.row[12] == ('cpu' if side == 'python' else 'R2025b'), job.row
    assert job.published == ['a__b.npz'] and job.facts['captures'] == '1', (job.published, job.facts)
    assert f'logs/{FLAT}.a1.{JOB}.log' in job.kept, sorted(job.kept)


def test_a_failed_run_still_says_its_pools(tmp_path: Path, project: Path) -> None:
    """A FAIL keeps its verdict and says the pool it opened before it failed."""
    log = _make_log(tmp_path / 'fixture.log', ['SPINTROPY_POOL_OPEN_S=7.125', 'EXAMPLE_EXIT 1', 'COMPUTE_S 9.000'])
    job, _ = _run_job(tmp_path, project, 'matlab', log, status=1)
    assert job.row[0] == 'FAIL', job.row
    assert (job.facts.get('pool_opens'), job.facts.get('pool_s')) == ('1', '7.125'), job.facts


def test_a_fragment_written_before_the_run_says_no_pool(tmp_path: Path, project: Path) -> None:
    """A job that ran nothing has no log to read: pool_opens=0 and pool_s=-, and its HARNESS row unchanged."""
    log = _make_log(tmp_path / 'fixture.log', ['SPINTROPY_POOL_OPEN_S=7.125', 'COMPUTE_S 1.000'])
    job, _ = _run_job(tmp_path, project, 'python', log, memory={'SLURM_MEM_PER_NODE': '0'})
    assert job.row[0] == 'HARNESS' and job.row[12] == 'memory', job.row
    assert (job.facts.get('pool_opens'), job.facts.get('pool_s')) == ('0', '-'), job.facts


#: (case, the log's bytes or None for no file, the summary)
POOL_SUMMARIES = (
    ('one opening', b'SPINTROPY_POOL_OPEN_S=12.345\n', '1 12.345'),
    ('several openings', b'SPINTROPY_POOL_OPEN_S=1.250\nx\nSPINTROPY_POOL_OPEN_S=2.5\n', '2 3.750'),
    ('none', b'starting\nCOMPUTE_S 1.000\n', '0 -'),
    ('an empty log', b'', '0 -'),
    ('no log', None, '0 -'),
    ('a log holding a NUL byte', b'\x00binary\nSPINTROPY_POOL_OPEN_S=4.000\n', '1 4.000'),
    ('a whole number, which neither side prints', b'SPINTROPY_POOL_OPEN_S=4\n', '1 -'),
    ('a negative value', b'SPINTROPY_POOL_OPEN_S=-1.000\n', '1 -'),
)


@pytest.mark.parametrize(
    ('log_bytes', 'expected'), [case[1:] for case in POOL_SUMMARIES], ids=[case[0] for case in POOL_SUMMARIES]
)
def test_the_pool_summary_reads_a_log_and_never_fails(tmp_path: Path, log_bytes: bytes | None, expected: str) -> None:
    """oneoff_pool_summary prints the count and the sum, or "-" for the sum, and returns 0 whatever the log."""
    path = tmp_path / 'example.log'
    if log_bytes is not None:
        path.write_bytes(log_bytes)
    finished = _library(tmp_path, 'oneoff_pool_summary', str(path))
    assert (finished.returncode, finished.stdout) == (0, expected + '\n'), finished.stdout + finished.stderr
