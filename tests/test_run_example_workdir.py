"""run_example.py --workdir: a bare-name save lands in the example's own directory.

THE FAILURE THIS PINS. A batch job's working directory is the repository
root: job.sbatch changes to SLURM_SUBMIT_DIR, which submit.sh makes the root,
and no runner layer changes it. So an example that saves by a bare name writes
its file into the checkout. Seven examples save that way (ct_selective,
mq_excitation, mq_conversion, kernel_from_87rb, kernel_from_antenna,
kernel_from_transm and snmr_gb1).

THE CONTRACT. With --workdir DIR the example runs in DIR, which must be empty
and is made if absent; every path the CALLER named -- the example, --plots-dir,
--capture-dir -- keeps the meaning it has in the caller's working directory;
each file the example left in DIR is named on a ``WORKDIR_LEFT`` line; and
``COMPUTE_S`` stays the last line of stdout. Without the flag nothing moves.

Every expectation is a place on the filesystem, observed: where a file landed
against where the caller stood and where the example was sent. The runner is a
private copy taken from SCRIPTS_UNDER_TEST (the repository by default; a
mutation run points it at a mutated copy), beside a link to the repository's
src/ so that an instrumented example still sits under the corpus root that
--capture-dir requires.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _paths import ROOT

#: Where the runner under test comes from: the repository, or a mutated copy.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

#: An instrumented example that passes in about a second.
CAPTURED_EXAMPLE = 'fundamentals/exchange_coupling/yamaguchi.py'

#: Writes a file by a bare name, as the seven examples do, and says where it ran.
STUB = """import os

print('STUB_CWD', os.getcwd())
with open('left.bin', 'wb') as handle:
    handle.write(b'saved by a bare name')
"""

#: The fixed shape of run_example.py's last line.
LAST_LINE = re.compile(r'^COMPUTE_S [0-9]+\.[0-9]{3}$')


@pytest.fixture(scope='module')
def runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A private copy of run_example.py, beside a link to the repository's src/."""
    tree = tmp_path_factory.mktemp('run_example_tree')
    (tree / 'scripts').mkdir()
    shutil.copy2(SOURCE / 'scripts' / 'run_example.py', tree / 'scripts' / 'run_example.py')
    (tree / 'src').symlink_to(ROOT / 'src')
    return tree / 'scripts' / 'run_example.py'


@pytest.fixture
def layout(tmp_path: Path) -> dict[str, Path]:
    """The caller's empty directory, the stub one level beside it, and a deeper workdir."""
    caller = tmp_path / 'caller'
    caller.mkdir()
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    (stubs / 'stub.py').write_text(STUB)
    return {
        'caller': caller,
        'stub': stubs / 'stub.py',
        # Deeper than the caller, so that a path the caller gave relative and
        # the runner resolved after moving would name a place that does not exist
        'workdir': tmp_path / 'deep' / 'er' / 'wd',
        'cache': tmp_path / 'cache',
    }


def _run(runner: Path, arguments: list[str], cwd: Path, cache: Path) -> subprocess.CompletedProcess[str]:
    """run_example.py with the given arguments, from cwd, in a clean environment."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ('PYTHONPATH', 'SPINTROPY_CAPTURE', 'SPINTROPY_CACHE')
    }
    environment['SPINTROPY_CACHE'] = str(cache)
    return subprocess.run(
        [sys.executable, str(runner), *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _stub_cwd(stdout: str) -> str:
    """The working directory the stub printed."""
    lines = [line for line in stdout.splitlines() if line.startswith('STUB_CWD ')]
    assert len(lines) == 1, f'the stub printed its directory {len(lines)} times: {stdout[-1500:]!r}'
    return lines[0].split(' ', 1)[1]


def test_a_bare_save_lands_in_the_workdir_not_the_caller(runner: Path, layout: dict[str, Path]) -> None:
    """The stub, named relative to the caller, runs in the workdir and saves there."""
    caller, workdir = layout['caller'], layout['workdir']
    finished = _run(
        runner,
        ['../stubs/stub.py', '--workdir', str(workdir), '--plots-dir', 'plots_rel'],
        caller,
        layout['cache'],
    )
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]

    # The example ran in the workdir, and its bare-name file is there
    assert os.path.realpath(_stub_cwd(finished.stdout)) == os.path.realpath(workdir)
    assert (workdir / 'left.bin').is_file()
    assert not (caller / 'left.bin').exists(), 'the bare-name save landed in the caller directory'

    # Reported before COMPUTE_S, which stays the last line
    lines = finished.stdout.splitlines()
    assert 'WORKDIR_LEFT left.bin' in lines
    assert LAST_LINE.match(lines[-1]), f'the last line is {lines[-1]!r}'
    assert lines.index('WORKDIR_LEFT left.bin') < len(lines) - 1

    # A relative --plots-dir still means the caller's
    assert (caller / 'plots_rel').is_dir()
    assert not (workdir / 'plots_rel').exists(), 'a relative --plots-dir was resolved in the workdir'
    assert sorted(path.name for path in caller.iterdir()) == ['plots_rel']


def test_a_relative_capture_dir_still_means_the_callers(runner: Path, layout: dict[str, Path]) -> None:
    """The capture is written at exit, after the move, and still lands where the caller meant."""
    caller, workdir = layout['caller'], layout['workdir']
    example = runner.parent.parent / 'src' / 'spintropy' / 'examples' / CAPTURED_EXAMPLE
    finished = _run(
        runner,
        [str(example), '--capture-dir', 'caps_rel', '--workdir', str(workdir), '--plots-dir', str(caller / 'plots')],
        caller,
        layout['cache'],
    )
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]

    # The capture's name is the roster path with '/' as '__'
    capture = caller / 'caps_rel' / 'fundamentals__exchange_coupling__yamaguchi.npz'
    assert capture.is_file(), f'no capture under the caller; workdir holds {sorted(map(str, workdir.rglob("*")))}'
    assert not (workdir / 'caps_rel').exists(), 'a relative --capture-dir was resolved in the workdir'
    with np.load(capture) as archive:
        assert 'J' in archive.files


def test_a_non_empty_workdir_is_refused(runner: Path, layout: dict[str, Path]) -> None:
    """A stale directory could hand the example files it did not make: refused, and nothing runs."""
    caller, workdir = layout['caller'], layout['workdir']
    workdir.mkdir(parents=True)
    (workdir / 'stale.txt').write_text('left by an earlier run')
    finished = _run(
        runner,
        ['../stubs/stub.py', '--workdir', str(workdir), '--plots-dir', 'plots_rel'],
        caller,
        layout['cache'],
    )
    assert finished.returncode != 0
    assert str(workdir) in finished.stderr
    assert 'not empty' in finished.stderr

    # The stub never ran
    assert 'STUB_CWD' not in finished.stdout
    assert not (workdir / 'left.bin').exists()
    assert not (caller / 'left.bin').exists()


def test_without_workdir_the_cwd_is_the_callers(runner: Path, layout: dict[str, Path]) -> None:
    """Without the flag nothing moves: the stub runs, and saves, where the caller stands."""
    caller = layout['caller']
    finished = _run(runner, ['../stubs/stub.py', '--plots-dir', 'plots_rel'], caller, layout['cache'])
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert os.path.realpath(_stub_cwd(finished.stdout)) == os.path.realpath(caller)
    assert (caller / 'left.bin').is_file()
    lines = finished.stdout.splitlines()
    assert not [line for line in lines if line.startswith('WORKDIR_LEFT')]
    assert LAST_LINE.match(lines[-1]), f'the last line is {lines[-1]!r}'
