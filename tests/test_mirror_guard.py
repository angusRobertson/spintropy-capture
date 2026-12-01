"""scripts/lib/mirror_guard.sh: what a MATLAB run leaves in Spinach-main-live, and what is done about each.

THE FAILURES THIS PINS. Spinach writes beside its own code. Every create()
call makes ``scratch/spinach_job_<id>`` (create.m, its job_id and job_dir
lines), and the first one of a session is the parallel pool's
JobStorageLocation. A caching function saves into ``kernel/cache/``, and an
example that saves by a bare name overwrites a file upstream tracks. Removing
the new untracked files alone lets job directories pile up in scratch/ and
never looks at a tracked file. Where the mirror sits on a filesystem every
node shares, a cleanup that diffed scratch/ and deleted the difference would
delete another job's live pool storage.

THE CONTRACT, checked against a scratch git repository that stands for the
mirror:

* ``spinach_job_ids FILE...`` takes an identifier only where it is exactly 32
  lowercase hex digits after ``job identifier:``, the shape md5_hash.m prints,
  in both forms create.m prints. Nothing else ever becomes part of a path.
* ``spinach_job_remove MIRROR FILE...`` removes exactly the directories that
  the run's own output names, and never one that is a link.
* ``spinach_job_report MIRROR STATE FILE...`` counts what the output named,
  what of it is left, and what nothing names, and deletes nothing. A create()
  run with sys.output='hush' names nothing, so its storage is counted and left
  for a person to delete when no MATLAB job is running.
* ``mirror_guard_untracked_restore MIRROR STATE`` removes the untracked files
  the run added, once, and only after a start listing was taken.
* ``mirror_guard_tracked_check MIRROR STATE`` returns 1 with a ``mirror
  modified at`` record when a tracked file changed during the run, 0 silently
  when none did, and 2 with nothing on stdout when it cannot tell. It restores
  nothing, and it does not re-check a file that was already modified.
* ``mirror_guard_begin MIRROR STATE`` is silent on a clean mirror, and on one
  that was already modified it names, on stderr, the tracked files that differ
  from HEAD and the untracked files present, and still begins. It arms
  nothing for a mirror that is not its repository's top level or is named by an
  empty argument, and the restore and the tracked check given an empty mirror
  touch nothing: Spinach-main-live sits inside this checkout, and git given such
  a path answers for the repository around it.
* No function reads stdin, and those that take files return at once without
  one.

WHY THIS IS NOT THE CODE AGREEING WITH ITSELF. The output lines are create.m's
own, as MATLAB printed them. scratch/.gitignore is upstream's, byte for byte,
and a premise test checks both against the mirror. Every expectation is a
directory or file observed on disk, or git's own view of the repository. The
decoy directories make a loose pattern's harm observable:
``spinach_job_<31 hex>``, ``<33 hex>`` and ``<UPPER-case hex>`` are not
identifiers, and ``x/../../../victim`` reaches a directory beside the
repository through ``spinach_job_x``. A bare ``../../../victim`` cannot, since
``spinach_job_..`` names nothing, so it is kept only
as a line that must name nothing. The 33-digit decoy begins with the
identifier of the concurrent run's directory, so a pattern that does not end
at the 32nd digit removes live storage. That directory is made after the
start listing and named by nothing, and it stands for a concurrent run's pool:
it must survive every call here.

THE SCRIPTS UNDER TEST come from B1_TEST_ROOT (this repository by default; a
mutation run points it at a private copy of the tree). Every scratch file is
under this repository's tmp/. git is held below the scratch directory by
GIT_CEILING_DIRECTORIES, and reads no user or system configuration, so no call
can reach the shared checkout or its index.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from _paths import MATLAB, ROOT

#: The repository whose scripts are under test: this one, or a private tree that a mutation run builds.
TEST_ROOT = Path(os.environ.get('B1_TEST_ROOT', str(ROOT)))

#: The library under test.
LIB = TEST_ROOT / 'scripts' / 'lib' / 'mirror_guard.sh'

#: The exit status the harness gives a library that could not be sourced; no function returns it.
SOURCE_FAILED = 97

#: How long a call given no files may take, with stdin a pipe that is never closed.
STDIN_TIMEOUT = 10.0

#: How long any other call may take. A call that read stdin would block until then.
CALL_TIMEOUT = 60.0

#: create.m's identifier line, verbatim as MATLAB printed it for imaging/phase_encoding_2d in a corpus sweep.
#: report.m opens each line with '[', the call stack padded or cut to 50 characters, and ' ]  '.
MEASURED_ID = 'f3bf55a33a282fd8ac2998f5b880d060'
MEASURED_LINE = '[...run_isolated > run > phase_encoding_2d > create ]  job identifier: ' + MEASURED_ID

#: create.m's pool-reuse line: '         > job identifier:   ', then the last 32 characters of the running pool's
#: JobStorageLocation, verbatim from nmr_zerofield/earth_field_dfp's MATLAB output.
POOL_REUSE_ID = 'c8509d62fee933317ef3b35ade3a740b'
POOL_REUSE_LINE = '[...> run_isolated > run > earth_field_dfp > create ]           > job identifier:   ' + POOL_REUSE_ID

#: The call-stack prefix of phase_encoding_2d's identifier line, which the decoy lines borrow.
COSMOS_PREFIX = '[...run_isolated > run > phase_encoding_2d > create ]  '

#: phase_encoding_2d's output around its identifier line, verbatim.
PHASE_ENCODING_OUTPUT = (
    COSMOS_PREFIX + 'WARNING: the following functionality is disabled by the user',
    COSMOS_PREFIX + '         > detection of non-interacting subspaces',
    COSMOS_PREFIX + '         > Krylov propagation inside evolution() function',
    MEASURED_LINE,
    COSMOS_PREFIX + 'random number generator shuffled',
    COSMOS_PREFIX + 'starting a parallel pool with the following parameters:',
    COSMOS_PREFIX + '         > parallel profile:  processes',
    COSMOS_PREFIX + '         > workers requested: 1',
    COSMOS_PREFIX + '         > worker port range: 20001-44999',
    "Starting parallel pool (parpool) using the 'processes' profile ...",
    'Connected to parallel pool with 1 workers.',
)

#: earth_field_dfp's output around its pool-reuse line, verbatim. The line before it, the second create()'s own
#: identifier line, is left out, so that the pool-reuse form alone names this identifier.
EARTH_FIELD_PREFIX = '[...> run_isolated > run > earth_field_dfp > create ]  '
EARTH_FIELD_OUTPUT = (
    EARTH_FIELD_PREFIX + 'random number generator shuffled',
    EARTH_FIELD_PREFIX + 'a running Spinach parallel pool found:',
    EARTH_FIELD_PREFIX + '         > parallel profile: Processes',
    POOL_REUSE_LINE,
    EARTH_FIELD_PREFIX + '         > worker processes: 1',
    EARTH_FIELD_PREFIX + 'WARNING - this pool will be re-used',
    EARTH_FIELD_PREFIX + 'parallel pool ValueStore cleared.',
)

#: What a run prints before its first create(): the opening lines of phase_encoding_2d's output, verbatim but for
#: the repository's path, which is generic here. A run whose create() calls are hushed prints no identifier line at all,
#: so this is all it says about its job storage.
HUSHED_OUTPUT = (
    'Resetting Matlab path...',
    'Updating Matlab path...',
    'Running startup checks...',
    'Running startup checks...',
    'Spinach refused MATLAB R2025b (R2026a or later required); its release check is answered by '
    '/opt/spintropy/scripts/matlab_benchmarks/r2025b_shim, and every other startup check passed.',
    'MATLAB_RELEASE R2025b',
    'SPINACH_RELEASE_SHIM 1',
    'Running startup checks...',
)

#: A concurrent run's live pool storage: made after the start listing, and named by no output of this run.
CONCURRENT_ID = '625912eb9e58be7a8d071c5ccd65bd62'

#: Not identifiers. The 33-digit one begins with CONCURRENT_ID, and the UPPER-case one is CONCURRENT_ID raised.
HEX_31 = '5c111368f697799ab3279811e97c329'
HEX_33 = CONCURRENT_ID + 'f'
UPPER_32 = CONCURRENT_ID.upper()

#: The directories in scratch/ that no identifier names, made before the start listing.
DECOY_DIRECTORIES = tuple(f'spinach_job_{token}' for token in (HEX_31, HEX_33, UPPER_32, 'x'))

#: The tokens of the decoy lines. Through spinach_job_x, the last reaches the victim beside the repository.
DECOY_TOKENS = (HEX_31, HEX_33, UPPER_32, '../../../victim', 'x/../../../victim')

#: The storage of a run whose create() calls are hushed: more than the 5 names the report lists.
HUSHED_IDS = (
    '041588b72ac8fa6d8267239df1ff865b',
    'bec116c953882d8336bbc201af19d11b',
    '3aa7d15741a0eb4f46092808a097a347',
    'f4035735beb35735c9e5eee99635bf9c',
    'cd964d23c5a62961b46810dbd1bb6a59',
    '0a117e063730d81e1f9326808254dbf1',
    '06a36a5b625b19651472c0e212dd3b01',
)

#: A valid identifier whose directory is a link.
LINKED_ID = 'bd4f1588ac53b019d4eb7f6aa7d73d51'

#: Upstream's scratch/.gitignore, byte for byte, with no newline at the end: it ignores every job directory.
SCRATCH_GITIGNORE = b'*\n!.gitignore\n!readme.txt'

#: The files the scratch repository tracks, standing for the mirror at HEAD.
TRACKED_FILES = {
    'examples/x/ct_pulse.mat': b'MATLAB 5.0 MAT-file: the waveform upstream ships\n',
    'examples/x/top_q_rep_time_single.fig': b'MATLAB 5.0 MAT-file: the figure upstream ships\n',
    'kernel/cache/bos_product_table.m': b'function bos_product_table()\nend\n',
    'scratch/.gitignore': SCRATCH_GITIGNORE,
    'scratch/readme.txt': b'Job storage goes here.\n',
}

#: The tracked file an example's save() overwrites, and a second one that its savefig() could.
SAVED = 'examples/x/ct_pulse.mat'
FIGURE = 'examples/x/top_q_rep_time_single.fig'

#: The stop record's first line, at column 0, stamped by printf's %(%Y-%m-%dT%H:%M:%S%z)T.
RECORD_HEAD = re.compile(r'^mirror modified at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4})$')

#: How the report opens the line that lists what nothing named.
UNNAMED_PREFIX = (
    "  left in place, unnamed by this run's output (a concurrent MATLAB run's live job storage, "
    "or a create() run with sys.output='hush'): "
)

#: What the report prints when no listing was taken at the start of the run.
UNKNOWN_LINE = 'SPINACH_JOB_STORAGE unknown (no listing from the start of the run)'

#: An identifier standing alone: 32 lowercase hex digits with no hex digit on either side.
IDENTIFIER = re.compile(r'(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])')

#: spinach_job_remove's one line: 'removed <n> job storage director(ies)'.
REMOVED_LINE = re.compile(r'^removed (\d+) job storage director\(ies\)$')

#: Untracked files an earlier run left in the mirror: more than the three names begin's warning lists.
LEFTOVERS = tuple(f'kernel/cache/left by an earlier run {number}.mat' for number in range(4))


@dataclass(frozen=True)
class Scene:
    """A scratch repository standing for the mirror, and everything around it."""

    #: The scratch directory under the repository's tmp/: git's ceiling, and every child's working directory's parent.
    base: Path
    #: The repository that stands for Spinach-main-live.
    mirror: Path
    #: A directory beside the repository, which no call may reach.
    victim: Path
    #: The run's state directory, which mirror_guard_begin makes.
    state: Path
    #: The run's per-example MATLAB output files, one per example.
    logs: Path
    #: An empty working directory for every child, so that a relative path reaches nothing outside the scene.
    cwd: Path
    #: The environment every child runs in.
    environment: dict[str, str]


@dataclass(frozen=True)
class Call:
    """What one call of a library function did."""

    returncode: int
    stdout: str
    stderr: str


def _environment(base: Path) -> dict[str, str]:
    """This environment, less every git setting and every bash start-up hook, held inside base."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith('GIT_') and name not in ('BASH_ENV', 'ENV', 'CDPATH', 'SHELLOPTS', 'BASHOPTS')
    }
    home = base / 'home'
    home.mkdir()
    child_tmp = base / 'tmp'
    child_tmp.mkdir()
    environment.update(
        GIT_CEILING_DIRECTORIES=str(base),
        GIT_CONFIG_NOSYSTEM='1',
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / '.config'),
        TMPDIR=str(child_tmp),
    )
    return environment


def _git(environment: dict[str, str], directory: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run git in directory, without raising."""
    return subprocess.run(
        ['git', '-C', str(directory), *arguments],
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=CALL_TIMEOUT,
    )


def _git_checked(environment: dict[str, str], directory: Path, *arguments: str) -> str:
    """Run git in directory, and return its stdout; it must succeed."""
    finished = _git(environment, directory, *arguments)
    assert finished.returncode == 0, f'git {" ".join(arguments)} failed in {directory}: {finished.stderr}'
    return finished.stdout


def _is_repository(environment: dict[str, str], directory: Path) -> bool:
    """Whether git finds a repository at or above directory, short of the ceiling."""
    return _git(environment, directory, 'rev-parse', '--git-dir').returncode == 0


def _write_files(root: Path, files: dict[str, bytes]) -> None:
    """Write each file under root, making its directories."""
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _commit(environment: dict[str, str], directory: Path, paths: Iterable[str]) -> None:
    """Make directory a repository whose one commit tracks exactly paths."""
    paths = tuple(paths)
    _git_checked(environment, directory, '-c', 'init.defaultBranch=main', 'init', '-q')
    _git_checked(environment, directory, 'add', '--', *paths)
    _git_checked(
        environment,
        directory,
        '-c',
        'user.name=t',
        '-c',
        'user.email=t@t',
        '-c',
        'commit.gpgsign=false',
        'commit',
        '-q',
        '-m',
        'the mirror at HEAD',
    )
    tracked = _git_checked(environment, directory, 'ls-files', '-z').split('\0')
    assert sorted(name for name in tracked if name) == sorted(paths), f'the fixture tracks {tracked}'


@pytest.fixture
def scene() -> Iterator[Scene]:
    """A fresh repository standing for the mirror, with the decoys made, and the victim beside it."""
    # The library must be where the run says it is, or every test here says nothing
    assert LIB.is_file(), f'{LIB} does not exist (B1_TEST_ROOT is {os.environ.get("B1_TEST_ROOT", "unset")})'

    # Scratch goes under the repository's tmp/, never /tmp
    scratch_parent = ROOT / 'tmp'
    scratch_parent.mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix='mirror_guard-', dir=scratch_parent)).resolve()
    try:
        environment = _environment(base)
        work = base / 'work'
        mirror = work / 'upstream-fixture'
        victim = work / 'victim'
        cwd = base / 'cwd'
        logs = base / 'logs'
        for directory in (mirror, victim, cwd, logs):
            directory.mkdir(parents=True)

        # The repository at HEAD, tracking exactly what upstream's own ignore rules let it
        _write_files(mirror, TRACKED_FILES)
        _commit(environment, mirror, TRACKED_FILES)
        assert _git_checked(environment, mirror, 'rev-parse', '--show-toplevel').strip() == str(mirror)

        # The victim, beside the repository, with something in it to lose
        (victim / 'keep.txt').write_text('outside the mirror\n')

        # The decoys, there before the run begins
        for name in DECOY_DIRECTORIES:
            (mirror / 'scratch' / name).mkdir()

        yield Scene(
            base=base,
            mirror=mirror,
            victim=victim,
            state=base / 'state',
            logs=logs,
            cwd=cwd,
            environment=environment,
        )
    finally:
        shutil.rmtree(base)


def _call(
    scene: Scene, function: str, *arguments: str | Path, timeout: float = CALL_TIMEOUT, cwd: Path | None = None
) -> Call:
    """Run one library function in a fresh bash, with stdin a pipe that is never closed.

    communicate() would close stdin and hand a reader its end-of-file, so the
    output goes to files and the pipe stays open until the call has ended. The
    call runs in the scene's empty working directory unless `cwd` names another.
    """
    # Each call's output goes to files of its own, so that nothing can block on a full pipe
    record = Path(tempfile.mkdtemp(prefix=f'{function}-', dir=scene.base))
    stdout_path = record / 'stdout'
    stderr_path = record / 'stderr'
    command = ['bash', '-c', f'. "$0" || exit {SOURCE_FAILED}; "$@"', str(LIB), function, *map(str, arguments)]
    with open(stdout_path, 'wb') as stdout, open(stderr_path, 'wb') as stderr:
        process = subprocess.Popen(
            command,
            cwd=scene.cwd if cwd is None else cwd,
            env=scene.environment,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        assert process.stdin is not None
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The call and everything it started share the session it leads
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            pytest.fail(f'{function} did not return within {timeout} s with stdin a pipe that stays open')
        finally:
            process.stdin.close()

    # A library that cannot be sourced tests nothing
    result = Call(returncode, stdout_path.read_text(), stderr_path.read_text())
    assert returncode != SOURCE_FAILED, f'{LIB} could not be sourced: {result.stderr}'
    return result


def _begin(scene: Scene) -> None:
    """Take the start-of-run listings, which must succeed."""
    began = _call(scene, 'mirror_guard_begin', scene.mirror, scene.state)
    assert began.returncode == 0, f'mirror_guard_begin returned {began.returncode}: {began.stderr}'
    assert (scene.state / 'begun').exists(), 'mirror_guard_begin returned 0 without writing begun'


def _job_directory(scene: Scene, identifier: str, *, content: bool = False) -> Path:
    """Make scratch/spinach_job_<identifier>, as create() does; with content, as the pool's storage holds."""
    directory = scene.mirror / 'scratch' / f'spinach_job_{identifier}'
    directory.mkdir()
    if content:
        (directory / 'Job1').mkdir()
        (directory / 'Job1' / 'Task1.in.mat').write_bytes(b'MATLAB 5.0 MAT-file: a task in flight\n')
        (directory / 'matlab_metadata.mat').write_bytes(b'MATLAB 5.0 MAT-file: the pool\n')
    return directory


def _output(scene: Scene, name: str, lines: Iterable[str]) -> Path:
    """Write one example's MATLAB output, as a runner keeps it, one file per example."""
    path = scene.logs / name
    path.write_text(''.join(f'{line}\n' for line in lines))
    return path


def _named_outputs(scene: Scene) -> tuple[Path, Path]:
    """The two outputs that name the run's storage: one in each of create.m's forms, the decoys in the first."""
    decoy_lines = [f'{COSMOS_PREFIX}job identifier: {token}' for token in DECOY_TOKENS]
    phase_encoding = _output(scene, 'imaging_phase_encoding_2d.py.out', [*PHASE_ENCODING_OUTPUT, *decoy_lines])
    earth_field = _output(scene, 'nmr_zerofield_earth_field_dfp.py.out', EARTH_FIELD_OUTPUT)
    return phase_encoding, earth_field


def _identifiers_in(text: str) -> set[str]:
    """Every identifier the text names."""
    return set(IDENTIFIER.findall(text))


def _removed_count(removal: Call) -> int:
    """How many directories a removal says it removed: its one line of stdout, read."""
    lines = removal.stdout.splitlines()
    match = REMOVED_LINE.match(lines[0]) if len(lines) == 1 else None
    assert match is not None, f'spinach_job_remove printed {removal.stdout!r}'
    return int(match.group(1))


def _assert_untouched(scene: Scene, *survivors: Path) -> None:
    """The decoys, the victim and every named survivor are still there, with what they held."""
    for name in DECOY_DIRECTORIES:
        assert (scene.mirror / 'scratch' / name).is_dir(), f'{name} was removed, and it is no identifier'
    assert (scene.victim / 'keep.txt').is_file(), f'{scene.victim}, beside the mirror, was reached'
    for survivor in survivors:
        assert survivor.is_dir(), f'{survivor.name} was removed, and nothing named it'
        for content in ('Job1/Task1.in.mat', 'matlab_metadata.mat'):
            assert (survivor / content).is_file(), f'{survivor.name}/{content} was removed'


def test_the_fixture_quotes_upstream() -> None:
    """The lines and the ignore file the fixture quotes are what upstream's code makes."""
    create = (MATLAB / 'kernel' / 'create.m').read_text()
    report = (MATLAB / 'kernel' / 'utilities' / 'report.m').read_text()
    md5_hash = (MATLAB / 'kernel' / 'utilities' / 'md5_hash.m').read_text()

    # create.m's two identifier lines, the directory it makes, and the 32 hex digits md5_hash.m prints
    assert "report(spin_system,['job identifier: ' spin_system.sys.job_id]);" in create
    assert (
        "report(spin_system,['         > job identifier:   ' current_pool.Cluster.JobStorageLocation((end-31):end)]);"
        in create
    )
    assert "filesep 'spinach_job_'" in create
    assert "hashstr=sprintf('%.2x',hashstr);" in md5_hash

    # report.m's frame: '[', 50 characters of call stack, ' ]  ', then the message
    assert "report_string=['[' prefix_string ' ]  ' report_string];" in report
    for line, message in (
        (MEASURED_LINE, f'job identifier: {MEASURED_ID}'),
        (POOL_REUSE_LINE, f'         > job identifier:   {POOL_REUSE_ID}'),
    ):
        assert line[0] == '[' and line[51:55] == ' ]  ' and line[55:] == message, line

    # Upstream's own ignore rules for scratch/
    assert (MATLAB / 'scratch' / '.gitignore').read_bytes() == SCRATCH_GITIGNORE


def test_ids_are_exactly_32_lowercase_hex_digits(scene: Scene) -> None:
    """Of every line, only the two real identifiers come out; the decoys name nothing."""
    outputs = _named_outputs(scene)
    found = _call(scene, 'spinach_job_ids', *outputs)

    assert found.returncode == 0, found.stderr
    assert sorted(found.stdout.splitlines()) == sorted([MEASURED_ID, POOL_REUSE_ID]), found.stdout


def test_remove_takes_exactly_the_named_storage_and_the_report_counts_the_rest(scene: Scene) -> None:
    """The two named directories go; the decoys, the victim and a concurrent run's storage stay."""
    _begin(scene)

    # The run's own storage, made after begin: the pool's, with content, and a second call's, empty
    measured = _job_directory(scene, MEASURED_ID, content=True)
    pool_reuse = _job_directory(scene, POOL_REUSE_ID)

    # A concurrent run's live pool storage, made after begin, which nothing this run printed names
    concurrent = _job_directory(scene, CONCURRENT_ID, content=True)
    outputs = _named_outputs(scene)

    # Before the removal both named directories are left, and only the concurrent one is unnamed
    before = _call(scene, 'spinach_job_report', scene.mirror, scene.state, *outputs)
    assert before.stdout.splitlines()[:1] == ['SPINACH_JOB_STORAGE named=2 left_named=2 unnamed=1'], before.stdout

    # The removal takes exactly the two named directories
    removal = _call(scene, 'spinach_job_remove', scene.mirror, *outputs)
    assert removal.returncode == 0, removal.stderr
    assert _removed_count(removal) == 2
    assert not measured.exists() and not pool_reuse.exists()
    _assert_untouched(scene, concurrent)

    # A second removal, as a runner's exit trap makes after its own, finds nothing left to remove
    again = _call(scene, 'spinach_job_remove', scene.mirror, *outputs)
    assert again.returncode == 0, again.stderr
    assert _removed_count(again) == 0

    # The report counts and names the concurrent directory, and deletes nothing
    report = _call(scene, 'spinach_job_report', scene.mirror, scene.state, *outputs)
    lines = report.stdout.splitlines()
    assert lines[:1] == ['SPINACH_JOB_STORAGE named=2 left_named=0 unnamed=1'], report.stdout
    assert len(lines) == 2 and lines[1].startswith(UNNAMED_PREFIX), report.stdout
    assert _identifiers_in(lines[1]) == {CONCURRENT_ID}, lines[1]
    _assert_untouched(scene, concurrent)


def test_a_hushed_run_names_nothing_removes_nothing_and_is_counted(scene: Scene) -> None:
    """With no identifier line, every directory the run made is left, counted unnamed, and five are named."""
    _begin(scene)
    hushed = [_job_directory(scene, identifier) for identifier in HUSHED_IDS]
    output = _output(scene, 'spin_chemistry_cidnp_nz_1.py.out', HUSHED_OUTPUT)

    # No identifier, so nothing is removed
    found = _call(scene, 'spinach_job_ids', output)
    assert found.stdout == '', found.stdout
    removal = _call(scene, 'spinach_job_remove', scene.mirror, output)
    assert removal.returncode == 0, removal.stderr
    assert _removed_count(removal) == 0
    assert all(directory.is_dir() for directory in hushed)

    # The report counts all seven and names five of them
    report = _call(scene, 'spinach_job_report', scene.mirror, scene.state, output)
    lines = report.stdout.splitlines()
    assert lines[:1] == [f'SPINACH_JOB_STORAGE named=0 left_named=0 unnamed={len(HUSHED_IDS)}'], report.stdout
    assert len(lines) == 2 and lines[1].startswith(UNNAMED_PREFIX), report.stdout
    listed = _identifiers_in(lines[1])
    assert len(listed) == 5 and listed <= set(HUSHED_IDS), lines[1]
    assert all(directory.is_dir() for directory in hushed)
    _assert_untouched(scene)


def test_a_named_directory_that_is_a_link_is_left_alone(scene: Scene) -> None:
    """A job directory that is a link is neither followed nor removed, even when an identifier names it."""
    link = scene.mirror / 'scratch' / f'spinach_job_{LINKED_ID}'
    link.symlink_to(scene.victim, target_is_directory=True)
    output = _output(scene, 'imaging_spiral_2d.py.out', [f'{COSMOS_PREFIX}job identifier: {LINKED_ID}'])

    removal = _call(scene, 'spinach_job_remove', scene.mirror, output)
    assert removal.returncode == 0, removal.stderr
    assert _removed_count(removal) == 0
    assert link.is_symlink(), 'the link was removed'
    _assert_untouched(scene)


def test_the_untracked_restore_removes_only_what_the_run_added(scene: Scene) -> None:
    """A file new in kernel/cache/ goes, one that was there before stays, and job storage is not its business."""
    kept = scene.mirror / 'kernel' / 'cache' / 'kept before.mat'
    kept.write_bytes(b'untracked before the run began\n')
    _begin(scene)

    # What the run adds: a cache file with a space in its name, and a concurrent run's storage
    added = scene.mirror / 'kernel' / 'cache' / 'x y.mat'
    added.write_bytes(b'saved by sle_operators during the run\n')
    concurrent = _job_directory(scene, CONCURRENT_ID, content=True)

    restore = _call(scene, 'mirror_guard_untracked_restore', scene.mirror, scene.state)
    assert restore.returncode == 0, restore.stderr
    assert not added.exists(), restore.stdout + restore.stderr
    assert 'removed from the mirror: kernel/cache/x y.mat' in restore.stdout, restore.stdout
    assert kept.is_file(), 'a file that was untracked before the run was removed'

    # upstream's scratch/.gitignore keeps the restore out of every job directory
    _assert_untouched(scene, concurrent)
    for relative, content in TRACKED_FILES.items():
        assert (scene.mirror / relative).read_bytes() == content, relative

    # Once restored, a second call restores nothing, even a file that is new since
    assert (scene.state / 'untracked-restored').exists()
    late = scene.mirror / 'kernel' / 'cache' / 'late.mat'
    late.write_bytes(b'written after the restore\n')
    second = _call(scene, 'mirror_guard_untracked_restore', scene.mirror, scene.state)
    assert second.returncode == 0, second.stderr
    assert 'removed from the mirror' not in second.stdout, second.stdout
    assert late.is_file() and kept.is_file()


def test_the_tracked_check_records_a_change_and_restores_nothing(scene: Scene) -> None:
    """A tracked file overwritten during the run gives 1 and the stop record, and stays as the run left it."""
    _begin(scene)
    overwritten = TRACKED_FILES[SAVED] + b'overwritten by save() during the run\n'
    (scene.mirror / SAVED).write_bytes(overwritten)

    started = time.time()
    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert check.returncode == 1, check.stdout + check.stderr

    # The record: its stamped head line, the file named, and where to look
    lines = check.stdout.splitlines()
    head = RECORD_HEAD.match(lines[0]) if lines else None
    assert head is not None, check.stdout
    stamp = datetime.strptime(head.group(1), '%Y-%m-%dT%H:%M:%S%z').timestamp()
    assert abs(stamp - started) < 120, f'the record is stamped {head.group(1)}, not now'
    name = scene.mirror.name
    assert lines[1:] == [
        f'  1 tracked file(s) of {name}/ changed during this run: {SAVED}',
        f'  the mirror is the reference, so nothing here restores it: read git -C {name} diff --stat',
    ], check.stdout

    # Nothing is restored
    assert (scene.mirror / SAVED).read_bytes() == overwritten


def test_the_tracked_check_does_not_recheck_a_file_modified_before_the_run(scene: Scene) -> None:
    """A file already modified at begin passes however it changes; a file clean at begin is still checked."""
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'modified before the run\n')
    _begin(scene)
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'modified before the run, and again during it\n')

    # Only the file modified before the run has changed: silence and 0
    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert check.returncode == 0, check.stdout + check.stderr
    assert check.stdout == '' and check.stderr == ''

    # A file that was clean at begin is checked, and it alone is named
    (scene.mirror / FIGURE).write_bytes(TRACKED_FILES[FIGURE] + b'redrawn by savefig() during the run\n')
    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert check.returncode == 1, check.stdout + check.stderr
    lines = check.stdout.splitlines()
    assert len(lines) == 3 and RECORD_HEAD.match(lines[0]), check.stdout
    assert lines[1] == f'  1 tracked file(s) of {scene.mirror.name}/ changed during this run: {FIGURE}', check.stdout


def test_the_tracked_check_without_a_start_listing_returns_2_and_prints_nothing(scene: Scene) -> None:
    """With no state directory, even a real change gives 2, an empty stdout and a WARNING."""
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'overwritten during the run\n')
    assert not scene.state.exists()

    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert check.returncode == 2, check.stdout + check.stderr
    assert check.stdout == ''
    assert 'WARNING' in check.stderr, check.stderr


def test_the_tracked_check_returns_2_when_git_fails(scene: Scene) -> None:
    """A repository git can no longer read gives 2 and an empty stdout, never 0."""
    _begin(scene)
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'overwritten during the run\n')

    # git cannot read the repository, and finds none above it short of the ceiling
    (scene.mirror / '.git').rename(scene.base / 'moved.git')
    assert not _is_repository(scene.environment, scene.mirror)

    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert check.returncode == 2, check.stdout + check.stderr
    assert check.stdout == ''
    assert 'WARNING' in check.stderr, check.stderr


def test_begin_outside_a_repository_arms_nothing(scene: Scene) -> None:
    """begin fails without writing begun, and then nothing is restored, checked or counted."""
    plain = scene.base / 'work' / 'plain'
    _write_files(plain, TRACKED_FILES)
    kept = plain / 'kernel' / 'cache' / 'kept before.mat'
    kept.write_bytes(b'in the directory before the run began\n')
    assert not _is_repository(scene.environment, plain), 'git found a repository above the scratch directory'

    began = _call(scene, 'mirror_guard_begin', plain, scene.state)
    assert began.returncode == 1, began.stdout + began.stderr
    assert not (scene.state / 'begun').exists()

    # The restore warns and removes nothing
    (plain / 'kernel' / 'cache' / 'x y.mat').write_bytes(b'saved during the run\n')
    restore = _call(scene, 'mirror_guard_untracked_restore', plain, scene.state)
    assert restore.returncode == 0, restore.stderr
    assert 'WARNING' in restore.stdout + restore.stderr
    assert kept.is_file() and (plain / 'kernel' / 'cache' / 'x y.mat').is_file()

    # The tracked check cannot tell, and the report says it has no listing
    check = _call(scene, 'mirror_guard_tracked_check', plain, scene.state)
    assert check.returncode == 2 and check.stdout == '', check.stdout + check.stderr
    report = _call(scene, 'spinach_job_report', plain, scene.state, timeout=STDIN_TIMEOUT)
    assert report.stdout.splitlines() == [UNKNOWN_LINE], report.stdout


def test_a_failed_begin_keeps_the_restore_disarmed_after_git_recovers(scene: Scene) -> None:
    """begin failed, so the restore removes nothing, even once git can list the untracked files again."""
    plain = scene.base / 'work' / 'plain'
    _write_files(plain, TRACKED_FILES)
    kept = plain / 'kernel' / 'cache' / 'kept before.mat'
    kept.write_bytes(b'in the directory before the run began\n')
    assert not _is_repository(scene.environment, plain), 'git found a repository above the scratch directory'

    began = _call(scene, 'mirror_guard_begin', plain, scene.state)
    assert began.returncode == 1, began.stdout + began.stderr
    assert not (scene.state / 'begun').exists()

    # git works again, and the file from before the run is untracked in what it sees
    _commit(scene.environment, plain, TRACKED_FILES)
    untracked = _git_checked(scene.environment, plain, 'ls-files', '-z', '--others', '--exclude-standard')
    assert untracked.split('\0') == ['kernel/cache/kept before.mat', ''], untracked

    restore = _call(scene, 'mirror_guard_untracked_restore', plain, scene.state)
    assert restore.returncode == 0, restore.stderr
    assert 'WARNING' in restore.stdout + restore.stderr
    assert kept.is_file(), 'the restore ran on a failed start listing, and removed a file from before the run'


def test_no_function_reads_stdin_when_given_no_files(scene: Scene) -> None:
    """With stdin a pipe that never closes, the calls given no files return 0 at once and print nothing."""
    found = _call(scene, 'spinach_job_ids', timeout=STDIN_TIMEOUT)
    assert (found.returncode, found.stdout, found.stderr) == (0, '', '')

    removal = _call(scene, 'spinach_job_remove', scene.mirror, timeout=STDIN_TIMEOUT)
    assert (removal.returncode, removal.stdout, removal.stderr) == (0, '', '')

    # The report given no files names nothing, and still counts
    _begin(scene)
    _job_directory(scene, CONCURRENT_ID, content=True)
    report = _call(scene, 'spinach_job_report', scene.mirror, scene.state, timeout=STDIN_TIMEOUT)
    assert report.stdout.splitlines()[:1] == ['SPINACH_JOB_STORAGE named=0 left_named=0 unnamed=1'], report.stdout


def test_begin_announces_a_mirror_that_was_already_modified(scene: Scene) -> None:
    """A clean mirror begins silently; one modified already is named on stderr, and still begins.

    `instrument_examples.py stage` copies the mirror's examples/ into every
    template, so a tracked file that a MATLAB run by hand overwrote feeds every
    later run; and what a run that could not finish its cleanup left behind is
    every later run's start listing, so no end of a run checks or removes it.
    Neither may pass unsaid.
    """
    name = scene.mirror.name

    # A clean mirror: nothing on either stream
    clean = _call(scene, 'mirror_guard_begin', scene.mirror, scene.state)
    assert clean.returncode == 0, clean.stderr
    assert (clean.stdout, clean.stderr) == ('', ''), clean.stdout + clean.stderr

    # Modified before the run: a tracked file overwritten, as a save() by hand leaves it, and four leftovers
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'overwritten by a MATLAB run by hand\n')
    for relative in LEFTOVERS:
        (scene.mirror / relative).write_bytes(b'left by a run whose cleanup did not finish\n')
    began = _call(scene, 'mirror_guard_begin', scene.mirror, scene.state)

    # It still begins, prints nothing on stdout, and names both kinds on stderr, three names of each at most
    assert began.returncode == 0, began.stderr
    assert (scene.state / 'begun').exists()
    assert began.stdout == ''
    assert began.stderr.splitlines() == [
        f'WARNING: {name} was already modified when this run began, '
        "so the run computes from a tree that is not upstream's:",
        f'  1 tracked file(s) differ from HEAD: {SAVED}',
        f'  4 untracked file(s): {", ".join(LEFTOVERS[:3])}, and 1 more',
        '  nothing here restores or removes them, and the end of the run checks only what changes after now: '
        f'read git -C {name} status',
    ], began.stderr

    # The end of the run still leaves both alone
    check = _call(scene, 'mirror_guard_tracked_check', scene.mirror, scene.state)
    assert (check.returncode, check.stdout) == (0, ''), check.stdout + check.stderr
    restore = _call(scene, 'mirror_guard_untracked_restore', scene.mirror, scene.state)
    assert restore.returncode == 0 and 'removed from the mirror' not in restore.stdout, restore.stdout
    assert all((scene.mirror / relative).is_file() for relative in LEFTOVERS)


def test_begin_arms_nothing_for_a_mirror_inside_another_repository(scene: Scene) -> None:
    """A directory that is not its repository's top level is refused.

    Spinach-main-live sits inside this checkout, so were its .git ever missing,
    git given its path would answer for the checkout around it, and the restore
    would remove that repository's new files at paths joined to the mirror's.
    The directory here has the mirror's own shape, scratch/ included, so that
    only the repository question can refuse it.
    """
    nested = scene.mirror / 'vendored'
    _write_files(nested, {'kernel/cache/bos_product_table.m': b'function bos_product_table()\nend\n'})
    _write_files(nested, {'scratch/.gitignore': SCRATCH_GITIGNORE})
    assert _git_checked(scene.environment, nested, 'rev-parse', '--show-prefix').strip() == 'vendored/'

    # begin refuses it, and arms nothing
    began = _call(scene, 'mirror_guard_begin', nested, scene.state)
    assert began.returncode == 1, began.stdout + began.stderr
    assert not (scene.state / 'begun').exists()

    # So nothing is removed or checked against it
    added = nested / 'kernel' / 'cache' / 'x y.mat'
    added.write_bytes(b'saved during the run\n')
    restore = _call(scene, 'mirror_guard_untracked_restore', nested, scene.state)
    assert restore.returncode == 0 and 'WARNING' in restore.stderr, restore.stdout + restore.stderr
    assert added.is_file()
    check = _call(scene, 'mirror_guard_tracked_check', nested, scene.state)
    assert (check.returncode, check.stdout) == (2, ''), check.stdout + check.stderr


def test_an_empty_mirror_argument_touches_nothing(scene: Scene) -> None:
    """An empty mirror argument arms, removes and checks nothing.

    `git -C ''` answers for the working directory's repository, and the restore
    joins each path it removes to the mirror's, so an empty one would act on the
    repository the caller stands in and remove at the filesystem's root. Every
    call here stands in the mirror, where git does find that repository, and the
    restore and the check run against a start listing that was taken, so that
    only the empty argument can stop them.
    """
    # begin, given an empty mirror, arms nothing
    began = _call(scene, 'mirror_guard_begin', '', scene.state, cwd=scene.mirror)
    assert began.returncode == 1, began.stdout + began.stderr
    assert not (scene.state / 'begun').exists()

    # A start listing of the real mirror, then a run's writes: a new untracked file, and a tracked file changed
    _begin(scene)
    added = scene.mirror / 'kernel' / 'cache' / 'x y.mat'
    added.write_bytes(b'saved by sle_operators during the run\n')
    (scene.mirror / SAVED).write_bytes(TRACKED_FILES[SAVED] + b'overwritten during the run\n')

    # The restore, given an empty mirror, warns, removes nothing, and claims to have removed nothing
    restore = _call(scene, 'mirror_guard_untracked_restore', '', scene.state, cwd=scene.mirror)
    assert restore.returncode == 0, restore.stderr
    assert 'WARNING' in restore.stderr, restore.stdout + restore.stderr
    assert 'removed from the mirror' not in restore.stdout, restore.stdout
    assert added.is_file()

    # The tracked check, given an empty mirror, cannot tell, and prints nothing on stdout
    check = _call(scene, 'mirror_guard_tracked_check', '', scene.state, cwd=scene.mirror)
    assert (check.returncode, check.stdout) == (2, ''), check.stdout + check.stderr
