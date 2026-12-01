"""`compare_corpus.py build`'s `instrumented` column and `report`'s MISSING split, its ratios, and empty MATLAB arrays.

WHY THIS TEST EXISTS. A MISSING verdict says that one side, or both, holds no
capture, and nothing about why. One reason is that the side could never have
written one: an example whose `.py`, or whose instrumented `.m`, carries no
`spinach_capture(` call leaves no capture however often it runs. The
`instrumented` column records that per example, and `report` splits the MISSING
count by it, so that "has not run yet" and "has nothing to capture" stop sharing
one number.

What the column must read, by its design, with the cases of a source that is
absent, is not a file or will not read:

  * `yes` when the example under `src/spintropy/examples/` and its MATLAB copy
    under `Validation/matlab-examples/` both call `spinach_capture(`;
  * `no` when either does not, or is absent, or is not a file, or exists and
    will not read; in that last case alone `build` names the source, under a
    NOT READ line, rather than stopping on it. The MATLAB copy is read only after
    a `.py` that calls the hook, so a copy behind a bare `.py` is never read, and
    is not named even if it would not read;
  * `-` when the roster has no row for the example, so that no `.m` can be named.

The MATLAB copy is the one the roster's SECOND column names, and a row's two
columns need not agree. So the copy of `fake/three.py` at the roster's path has
no call, while a decoy at the suffix-swapped path, `fake/three.m`, has one: a
suffix swap reads `yes` there, and the roster `no`. `fake/four.py` has a calling
decoy at the swapped path and no roster row, so only the roster gives it `-`.
`fake/five.py` calls the hook on its MATLAB side only, so a check of that side
alone would read `yes`.

Three examples have a source with nothing to read. The copy the roster names for
`fake/six.py` is never written; `fake/seven.py` is never written itself,
although its runtime row gives it a row of the table; and the copy the roster
names for `fake/eight.py` is a directory. Each reads `no`, not `-`, because the
roster does name its copy, and none is named under NOT READ, because a file that
is not there is not one that will not read. A build that books a missing copy as
off the roster reads `-` for six and eight; one that reads a path without first
asking whether it is there names all three; and one that asks whether the path
exists, rather than whether it is a file, names eight.

The column is appended, so the eighteen columns before it keep their places.
EARLIER_COLUMNS pins them in their order: the header line of the tracked table,
and `compare_corpus.HEADER`, as both read before the column was appended. The
tracked table must carry `compare_corpus.HEADER` itself, every
column in its order, because the tool that renders the corpus parity page from
it reads it through `compare_corpus.HEADER` and refuses a table that lacks any
HEADER column; a change to HEADER and the rebuilt table therefore land in one
commit. That guard is for the corpus table alone:
`Validation/test_parity.tsv` lacks `compare_tests.HEADER`'s `matlab_release` by
design, because the physics page reads only the columns it renders.

`report` ends the MISSING line with `, of which N have a side with no capture
call`, N counting the MISSING rows whose column reads `no`, and then, only when
M is not zero, with `, and M off the roster (instrumentation unknown)`, M
counting the MISSING rows that read `-`. The sandbox holds MISSING rows that read
`yes`, `no` and `-`, and compared rows that read `no`, so N differs from the
MISSING count, from the count of rows that read `no`, and from the count of
MISSING rows that do not read `yes`. Given a capture on both sides,
`fake/four.py` still reads `-` but is no longer MISSING, so the second clause
must go, and a count of every row that reads `-` would keep it. A table built
before the column existed has no split to give, and `report` must still read it.

THE RATIOS. `compute_speedup`, `wall_speedup` and `memory_ratio` divide
MATLAB's runtime row by Python's, and are booked only when both rows' status is
PASS, because a FAIL or TIMEOUT row's times and peak are not a finished run's.
The sandbox gives every example the same times and peaks and a pair of statuses:
PASS on both sides for two of them, and for each of the rest PASS on one side
beside a status the tables hold other than PASS (FAIL, TIMEOUT, NOPAIR or `-`)
on the other. So a gate on one side alone books a ratio where `-` is due, as
does no gate.

AN EMPTY MATLAB ARRAY. `save -v7.3` writes no elements for an empty array. The
dataset holds the array's size instead, as uint64 in MATLAB's own order, with
the attributes `MATLAB_class` and `MATLAB_empty` (1). As R2025b writes it, by
`save -v7.3` and by spinach_capture.m, read back with h5py: `zeros(0,3)` stores
[0 3], `zeros(3,0)` [3 0], `zeros(2,0,4)` [2 0 4], `[]` [0 0], and
`MATLAB_class` names the class, `logical`, `int32` and `single` among them. The
fixtures here write that layout with h5py. A `load_mat` that read the size as
the data would book the two `parallelization` benchmarks, which capture a 0x0
`n` on both sides, SHAPE_MISMATCH `n(0, 0)vs(2,)`. A non-square size tells
MATLAB's order from its reverse, and a uint64 array holding the same numbers
without the attribute must still read as data, so the attribute, not the dtype,
decides.

Every expected value of the sandboxed tests follows from the files the sandbox
writes, from the column's vocabulary and the report's wording as the design
states them, from the EARLIER_COLUMNS literal taken from the tracked table and
HEADER before the column was appended, or, for the ratios, from the times the
sandbox writes at the two decimals the table prints; none is read back from the
implementation. The tracked-table test compares the repository's table with
`compare_corpus.HEADER` itself; what pins HEADER independently is
EARLIER_COLUMNS, in the column-order test.

Scratch trees go under `tmp/`, not pytest's `tmp_path`, which resolves to `/tmp`
wherever `TMPDIR` is unset.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import sys
import tempfile
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, NamedTuple

import h5py
import numpy as np
import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))

import compare_corpus  # noqa: E402

# A call to the capture hook, as each language's instrumented sources spell it
PY_CALL = 'spectrum = fid\nspinach_capture(spectrum=spectrum)\n'
ML_CALL = "spectrum = fid;\nspinach_capture('spectrum',spectrum);\n"

# The same sources without the call
PY_BARE = 'spectrum = fid\n'
ML_BARE = 'spectrum = fid;\n'

# What the sandbox puts at a source path: a file with the call, a file without it, or an empty directory
Holds = Literal['calls', 'bare', 'directory']

# The text of each kind of file, by language
PY_TEXT = {'calls': PY_CALL, 'bare': PY_BARE}
ML_TEXT = {'calls': ML_CALL, 'bare': ML_BARE}

# What the compared examples capture, the same on both sides
ARRAYS = {'spectrum': np.arange(4.0)}


class Case(NamedTuple):
    """One example of the sandbox: the files written for it, and the column they call for."""

    # The roster's second column, `.py` suffix and all; None writes no roster row
    roster_m: str | None
    # What each path written under Validation/matlab-examples/ holds
    copies: dict[str, Holds]
    # What the example's own path under src/spintropy/examples/ holds; None writes nothing there
    python: Holds | None
    # Whether a capture is written on the Python side, and on the MATLAB side
    captured: tuple[bool, bool]
    # The column the design calls for, given the files above
    instrumented: str


CASES = {
    # Both sides call the hook, and the copy sits where the roster puts it, under another directory
    'fake/one.py': Case('upstream/layout/one.py', {'upstream/layout/one.m': 'calls'}, 'calls', (True, False), 'yes'),
    # The roster names the same path in both trees, and the copy there has no call
    'fake/two.py': Case('fake/two.py', {'fake/two.m': 'bare'}, 'calls', (False, False), 'no'),
    # The roster's copy has no call, and a decoy at the suffix-swapped path has one
    'fake/three.py': Case(
        'upstream/layout/three.py',
        {'upstream/layout/three.m': 'bare', 'fake/three.m': 'calls'},
        'calls',
        (False, True),
        'no',
    ),
    # No roster row, so no copy can be named, although one at the swapped path calls the hook
    'fake/four.py': Case(None, {'fake/four.m': 'calls'}, 'calls', (True, False), '-'),
    # Only the MATLAB side calls the hook, and both sides hold a capture all the same
    'fake/five.py': Case('fake/five.py', {'fake/five.m': 'calls'}, 'bare', (True, True), 'no'),
    # The roster names a copy that is never written, and nothing is written at the swapped path either
    'fake/six.py': Case('upstream/layout/six.py', {}, 'calls', (True, False), 'no'),
    # The example itself is never written, while the copy the roster names calls the hook
    'fake/seven.py': Case('fake/seven.py', {'fake/seven.m': 'calls'}, None, (False, True), 'no'),
    # The roster names a copy that is a directory, and both sides hold a capture all the same
    'fake/eight.py': Case('fake/eight.py', {'fake/eight.m': 'directory'}, 'calls', (True, True), 'no'),
}

# The examples whose source holds nothing to read: a copy never written, an example never written, a directory
NOTHING_TO_READ = ('fake/six.py', 'fake/seven.py', 'fake/eight.py')

# The source made unreadable, by side: `fake/one.py` itself, or the copy its roster row names
UNREADABLE = {
    'python': Path('src', 'spintropy', 'examples', 'fake', 'one.py'),
    'matlab': Path('Validation', 'matlab-examples', 'upstream', 'layout', 'one.m'),
}

# The table's columns before `instrumented`, in their order: the header line of
# Validation/parity_comparison.tsv, and compare_corpus.HEADER, both read before
# the column was appended
EARLIER_COLUMNS = (
    'example',
    'verdict',
    'max_rel_diff',
    'worst_key',
    'keys_compared',
    'keys_python_only',
    'keys_matlab_only',
    'python_compute_s',
    'matlab_compute_s',
    'compute_speedup',
    'python_wall_s',
    'matlab_wall_s',
    'wall_speedup',
    'python_peak_mb',
    'matlab_peak_mb',
    'memory_ratio',
    'python_gpu',
    'matlab_gpu',
)

# The tracked corpus table, which the corpus parity page's renderer reads through compare_corpus.HEADER
TRACKED_TABLE = ROOT / 'Validation' / 'parity_comparison.tsv'

# Each example's status on the Python side and on the MATLAB side, for the ratio test
RATIO_STATUSES = {
    'fake/one.py': ('PASS', 'PASS'),
    'fake/two.py': ('FAIL', 'PASS'),
    'fake/three.py': ('PASS', 'FAIL'),
    'fake/four.py': ('TIMEOUT', 'PASS'),
    'fake/five.py': ('PASS', 'TIMEOUT'),
    'fake/six.py': ('-', 'PASS'),
    'fake/seven.py': ('PASS', 'NOPAIR'),
    'fake/eight.py': ('PASS', 'PASS'),
}

# The times and peak each side's runtime row records, the same for every example
PY_RUN = {'compute_s': '1.000', 'measured_s': '2.0', 'peak_rss_mb': '100.0'}
ML_RUN = {'compute_s': '2.000', 'measured_s': '8.0', 'peak_rss_mb': '300.0'}

# MATLAB's over Python's, at the table's two decimals: what each ratio reads when it is booked
BOOKED = {'compute_speedup': '2.00', 'wall_speedup': '4.00', 'memory_ratio': '3.00'}

# The columns each ratio divides, Python's and MATLAB's, copied into the table whatever the status
DIVIDED = {
    'python_compute_s': PY_RUN['compute_s'],
    'matlab_compute_s': ML_RUN['compute_s'],
    'python_wall_s': PY_RUN['measured_s'],
    'matlab_wall_s': ML_RUN['measured_s'],
    'python_peak_mb': PY_RUN['peak_rss_mb'],
    'matlab_peak_mb': ML_RUN['peak_rss_mb'],
}

# Empty arrays as R2025b was measured storing them: each one's size, in MATLAB's order, its class, and its dtype
EMPTIES = {
    'square': ((0, 0), 'double', np.float64),
    'wide': ((0, 3), 'double', np.float64),
    'tall': ((3, 0), 'double', np.float64),
    'three_axes': ((2, 0, 4), 'double', np.float64),
    'logical': ((0, 3), 'logical', np.bool_),
    'int32': ((0, 3), 'int32', np.int32),
    'single': ((0, 3), 'single', np.float32),
}


def missing_of(cases: dict[str, Case]) -> list[str]:
    """The examples of `cases` without a capture on one side or both, which read MISSING."""
    return [example for example, case in cases.items() if not all(case.captured)]


def reading(cases: dict[str, Case], examples: list[str], value: str) -> list[str]:
    """Those of `examples` whose column, by `cases`, reads `value`."""
    return [example for example in examples if cases[example].instrumented == value]


# The MISSING rows, and those of them that read `no` and `-`: six, four and one
MISSING = missing_of(CASES)
UNCALLED = reading(CASES, MISSING, 'no')
OFF_ROSTER = reading(CASES, MISSING, '-')


@pytest.fixture
def sandbox() -> Iterator[Path]:
    """A throwaway tree under the repository's `tmp/`, removed afterwards."""
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='compare-corpus-build-', dir=scratch))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write(path: Path, text: str) -> Path:
    """Write `text` at `path`, making its directory first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def write_source(path: Path, holds: Holds, texts: dict[str, str]) -> None:
    """Put at `path` what `holds` names: the file of that kind from `texts`, or an empty directory."""
    if holds == 'directory':
        path.mkdir(parents=True)
    else:
        write(path, texts[holds])


def write_npz(path: Path) -> None:
    """A Python-side capture of ARRAYS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ARRAYS)


def write_mat(path: Path) -> None:
    """A MATLAB-side capture of ARRAYS, transposed as `save -v7.3` stores it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as handle:
        for key, value in ARRAYS.items():
            handle[key] = np.asarray(value).T


def write_matlab_empty(handle: h5py.File, key: str, size: tuple[int, ...], matlab_class: str = 'double') -> None:
    """Write `key` as `save -v7.3` writes an empty array of `size` and `matlab_class`: its size, and two attributes."""
    handle[key] = np.array(size, dtype=np.uint64)
    handle[key].attrs['MATLAB_class'] = np.bytes_(matlab_class.encode('ascii'))
    handle[key].attrs['MATLAB_empty'] = np.uint8(1)


def write_runtimes(sandbox: Path, monkeypatch: pytest.MonkeyPatch, statuses: dict[str, tuple[str, str]]) -> None:
    """A runtime table for each side, PY_RUN or ML_RUN on every row beside its status in `statuses`, in use."""
    columns = ('example', 'status', 'compute_s', 'measured_s', 'peak_rss_mb')
    for side_index, (attribute, run) in enumerate((('PY_RUNTIMES', PY_RUN), ('ML_RUNTIMES', ML_RUN))):
        rows = ''.join(
            '\t'.join((example, pair[side_index], run['compute_s'], run['measured_s'], run['peak_rss_mb'])) + '\n'
            for example, pair in statuses.items()
        )
        table = write(sandbox / 'Validation' / f'{attribute.lower()}.tsv', '\t'.join(columns) + '\n' + rows)
        monkeypatch.setattr(compare_corpus, attribute, table)


def build_corpus(sandbox: Path, monkeypatch: pytest.MonkeyPatch, cases: dict[str, Case] = CASES) -> None:
    """Write `cases` into the sandbox, and point every path `build` and `report` read at it.

    Laid out as `test_capture_provenance.build_corpus` lays out its sandbox: the
    examples under `src/spintropy/examples/`, the MATLAB copies under
    `Validation/matlab-examples/`, the captures flat under `Validation/python-data/`
    and `Validation/matlab-data/`, one runtime table for both sides, and a roster.
    """
    examples = sandbox / 'src' / 'spintropy' / 'examples'
    copies = sandbox / 'Validation' / 'matlab-examples'
    py_data, ml_data = sandbox / 'Validation' / 'python-data', sandbox / 'Validation' / 'matlab-data'

    # Each example's sources, its captures, and its roster row if it has one
    roster_rows = []
    for example, case in cases.items():
        if case.python is not None:
            write_source(examples / example, case.python, PY_TEXT)
        for copy, holds in case.copies.items():
            write_source(copies / copy, holds, ML_TEXT)
        stem = example[: -len('.py')].replace('/', '__')
        if case.captured[0]:
            write_npz(py_data / f'{stem}.npz')
        if case.captured[1]:
            write_mat(ml_data / f'{stem}.mat')
        if case.roster_m is not None:
            roster_rows.append(f'{example}\t{case.roster_m}\n')

    # Every example has a runtime row, which is what gives it a row of the table
    runtime_rows = ''.join(f'{example}\t1.0\n' for example in cases)
    runtimes = write(sandbox / 'Validation' / 'runtimes.tsv', 'example\tcompute_s\n' + runtime_rows)
    roster = write(sandbox / 'Validation' / 'corpus' / 'roster.txt', ''.join(roster_rows))

    monkeypatch.setattr(compare_corpus, 'ROOT', sandbox)
    monkeypatch.setattr(compare_corpus, 'PY_DATA', py_data)
    monkeypatch.setattr(compare_corpus, 'ML_DATA', ml_data)
    monkeypatch.setattr(compare_corpus, 'MATLAB_EXAMPLES', copies)
    monkeypatch.setattr(compare_corpus, 'PY_RUNTIMES', runtimes)
    monkeypatch.setattr(compare_corpus, 'ML_RUNTIMES', runtimes)
    monkeypatch.setattr(compare_corpus, 'ROSTER', roster)
    # Both point INTO the sandbox, so no test can write the real parity table or
    # pick up the real fit declarations
    monkeypatch.setattr(compare_corpus, 'TABLE', sandbox / 'parity_comparison.tsv')
    monkeypatch.setattr(compare_corpus, 'FIT_COMPARABLES', sandbox / 'fit_comparables.tsv')


def read_back(table: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """The table as written: its own header line, and each row by that header's column names."""
    lines = table.read_text(encoding='utf-8').splitlines()
    header = lines[0].split('\t')
    rows = {}
    for line in lines[1:]:
        fields = line.split('\t')
        assert len(fields) == len(header), line
        rows[fields[0]] = dict(zip(header, fields))
    return header, rows


def missing_lines(out: str) -> list[str]:
    """The lines of `report`'s output that speak of MISSING rows."""
    return [line for line in out.splitlines() if 'MISSING' in line]


def test_the_column_reads_both_sources_through_the_roster(sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`yes`, `no`, `no` and `-` for one, two, three and four, and `no` for five to eight."""
    build_corpus(sandbox, monkeypatch)

    compare_corpus.build()

    _, rows = read_back(compare_corpus.TABLE)
    assert set(rows) == set(CASES)
    # The premise of the split: the rows read MISSING exactly where a capture was left out
    missing = {example: row['verdict'].startswith('MISSING') for example, row in rows.items()}
    assert missing == {example: example in MISSING for example in CASES}
    assert {example: row['instrumented'] for example, row in rows.items()} == {
        example: case.instrumented for example, case in CASES.items()
    }


def test_a_source_with_nothing_to_read_reads_no_and_is_not_named(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Six, seven and eight read `no`, not `-`, and `build` prints no NOT READ line and names none of them.

    A file that is not there, or a directory where the file should be, means
    that this side cannot call the hook, which is what `no` says. It is not a
    file that exists and will not read, the one case `build` names, and naming
    it would send an operator after a permission or an I/O fault that is not there.
    """
    build_corpus(sandbox, monkeypatch)
    examples = sandbox / 'src' / 'spintropy' / 'examples'
    copies = sandbox / 'Validation' / 'matlab-examples'
    # The premise, read from the sandbox: no copy for six, no source for seven, and a directory as eight's copy
    assert not (copies / 'upstream' / 'layout' / 'six.m').exists()
    assert not (examples / 'fake' / 'seven.py').exists()
    assert (copies / 'fake' / 'eight.m').is_dir()

    compare_corpus.build()

    # Each of the three has a row, which its runtime row gives it, and the row reads `no`
    _, rows = read_back(compare_corpus.TABLE)
    assert {example: rows.get(example, {}).get('instrumented') for example in NOTHING_TO_READ} == dict.fromkeys(
        NOTHING_TO_READ, 'no'
    )
    # Nothing in the sandbox exists and will not read, so nothing is named
    out = capsys.readouterr().out
    assert 'NOT READ' not in out, out
    assert [line for line in out.splitlines() if any(example in line for example in NOTHING_TO_READ)] == [], out


@pytest.mark.parametrize('side', list(UNREADABLE))
def test_a_source_that_will_not_read_reads_no_and_is_named(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], side: str
) -> None:
    """`fake/one.py`, which reads `yes`, with one source mode 000: `build` books it `no`, names it, and goes on.

    A source that exists and will not read says nothing about whether the
    example calls the hook, so it must neither stop the build, which would cost
    every other example its row, nor pass unremarked as an example without a
    call. Each side in turn: `fake/one.py` calls the hook, so its MATLAB copy is
    read after it, and a guard around the first read alone would let the second
    stop the build.
    """
    build_corpus(sandbox, monkeypatch)
    source = sandbox / UNREADABLE[side]
    mode = source.stat().st_mode
    source.chmod(0o000)
    try:
        # The premise: this process can no longer read the source
        if os.access(source, os.R_OK):
            pytest.skip('a mode-000 file still reads here: the job runs as root, or the filesystem ignores the mode')
        compare_corpus.build()
    finally:
        source.chmod(mode)

    # The table is written, the unreadable example reads `no`, and every other is unchanged
    header, rows = read_back(compare_corpus.TABLE)
    assert header[-1] == 'instrumented', header
    expected = {example: case.instrumented for example, case in CASES.items()}
    expected['fake/one.py'] = 'no'
    assert {example: row['instrumented'] for example, row in rows.items()} == expected
    # The output names the one source that would not read, under its own line: the example, then the file
    lines = capsys.readouterr().out.splitlines()
    headings = [number for number, line in enumerate(lines) if 'NOT READ' in line]
    assert len(headings) == 1, lines
    assert lines[headings[0]].split()[0] == '1', lines[headings[0]]
    named = lines[headings[0] + 1].strip()
    assert named.startswith('fake/one.py: ') and 'PermissionError' in named and str(source) in named, named


def test_a_copy_behind_a_bare_source_is_not_read(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fake/five.py` is bare, so its MATLAB copy is never read: made mode 000, it is not named, and five reads `no`.

    `build` reads the copy only after a `.py` that calls the hook. A build that
    read both sides whatever the first said would name this copy under NOT READ.
    """
    build_corpus(sandbox, monkeypatch)
    copy = sandbox / 'Validation' / 'matlab-examples' / 'fake' / 'five.m'
    mode = copy.stat().st_mode
    copy.chmod(0o000)
    try:
        # The premise: this process can no longer read the copy
        if os.access(copy, os.R_OK):
            pytest.skip('a mode-000 file still reads here: the job runs as root, or the filesystem ignores the mode')
        compare_corpus.build()
    finally:
        copy.chmod(mode)

    # Five reads `no`, as its bare source says, and every other example is unchanged
    _, rows = read_back(compare_corpus.TABLE)
    assert {example: row['instrumented'] for example, row in rows.items()} == {
        example: case.instrumented for example, case in CASES.items()
    }
    # Nothing is named: the copy that would not read was never opened
    out = capsys.readouterr().out
    assert 'NOT READ' not in out, out


def test_the_column_is_appended_after_the_eighteen_columns_before_it(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header is EARLIER_COLUMNS in their order, then `instrumented`, and every row ends with the column's value."""
    build_corpus(sandbox, monkeypatch)

    compare_corpus.build()

    # The header, then every row: nineteen fields, the column in the last, read by position rather than by name
    header, *body = compare_corpus.TABLE.read_text(encoding='utf-8').splitlines()
    assert header.split('\t') == [*EARLIER_COLUMNS, 'instrumented']
    written = {fields[0]: fields for fields in (line.split('\t') for line in body)}
    assert {example: len(fields) for example, fields in written.items()} == dict.fromkeys(
        CASES, len(EARLIER_COLUMNS) + 1
    )
    assert {example: fields[-1] for example, fields in written.items()} == {
        example: case.instrumented for example, case in CASES.items()
    }


def test_the_tracked_table_carries_header_column_for_column() -> None:
    """The header line of the tracked `Validation/parity_comparison.tsv` is `compare_corpus.HEADER`, in its order.

    Read from this repository, never from a sandbox, because the committed table
    is the one that is published, and the one the parity pages are rendered and
    checked from. The physics table, `Validation/test_parity.tsv`, is not held
    to `compare_tests.HEADER` here: it lacks `matlab_release` by design.
    """
    # The header line alone: the rows are the verdicts of whichever build was kept
    with TRACKED_TABLE.open(encoding='utf-8') as handle:
        header = handle.readline().rstrip('\n').split('\t')
    assert header == compare_corpus.HEADER, (
        f'{TRACKED_TABLE.relative_to(ROOT)} has the header {header}, and compare_corpus.HEADER is '
        f'{compare_corpus.HEADER}. Commit the change to HEADER with a rebuild of the tracked table, and the .built '
        'file the build rewrites, that you would keep (both sides captured by one '
        'generation of the code), in the same commit; '
        'if no build can be kept, hold the HEADER change. The corpus parity page is rendered from the table read '
        'through compare_corpus.HEADER, and the renderer refuses a table that lacks any HEADER column.'
    )


def test_report_splits_the_missing_count_by_the_column(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Six MISSING rows, of which four read `no` and one reads `-`: both clauses, with those counts."""
    # N must differ from every count a wrong split could print: every MISSING
    # row, every row that reads `no`, and every MISSING row that does not read `yes`
    wrong_counts = {
        len(MISSING),
        sum(case.instrumented == 'no' for case in CASES.values()),
        sum(CASES[example].instrumented != 'yes' for example in MISSING),
    }
    assert len(UNCALLED) not in wrong_counts
    # And one MISSING row reads `-`, so the second clause is due
    assert OFF_ROSTER == ['fake/four.py']
    build_corpus(sandbox, monkeypatch)
    compare_corpus.build()
    capsys.readouterr()

    compare_corpus.report()

    lines = missing_lines(capsys.readouterr().out)
    assert len(lines) == 1, lines
    assert lines[0].split()[:2] == [str(len(MISSING)), 'MISSING'], lines[0]
    assert lines[0].endswith(
        f', of which {len(UNCALLED)} have a side with no capture call, '
        f'and {len(OFF_ROSTER)} off the roster (instrumentation unknown)'
    ), lines[0]


def test_report_gives_no_off_roster_clause_when_no_missing_row_reads_a_dash(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fake/four.py` given a capture on both sides: it still reads `-`, but no MISSING row does, so the clause goes."""
    cases = {**CASES, 'fake/four.py': CASES['fake/four.py']._replace(captured=(True, True))}
    missing = missing_of(cases)
    uncalled = reading(cases, missing, 'no')
    # The premise, in the cases: no MISSING row reads `-`, while a compared row still does
    assert reading(cases, missing, '-') == []
    assert reading(cases, list(cases), '-') == ['fake/four.py']
    build_corpus(sandbox, monkeypatch, cases)
    compare_corpus.build()
    capsys.readouterr()
    # The same premise, in the table as built
    _, rows = read_back(compare_corpus.TABLE)
    assert not rows['fake/four.py']['verdict'].startswith('MISSING'), rows['fake/four.py']
    assert rows['fake/four.py']['instrumented'] == '-', rows['fake/four.py']

    compare_corpus.report()

    lines = missing_lines(capsys.readouterr().out)
    assert len(lines) == 1, lines
    assert lines[0].split()[:2] == [str(len(missing)), 'MISSING'], lines[0]
    assert lines[0].endswith(f', of which {len(uncalled)} have a side with no capture call'), lines[0]
    assert 'off the roster' not in lines[0], lines[0]


def test_a_table_built_before_the_column_reports_no_split(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A table with no `instrumented` column has no split to give, and must not stop `report`."""
    build_corpus(sandbox, monkeypatch)
    compare_corpus.build()
    # The same table without the column, as a build before the column wrote it
    header, rows = read_back(compare_corpus.TABLE)
    older = [column for column in header if column != 'instrumented']
    body = ''.join('\t'.join(row[column] for column in older) + '\n' for row in rows.values())
    write(compare_corpus.TABLE, '\t'.join(older) + '\n' + body)
    capsys.readouterr()

    compare_corpus.report()

    lines = missing_lines(capsys.readouterr().out)
    assert len(lines) == 1, lines
    assert lines[0].split()[:2] == [str(len(MISSING)), 'MISSING'], lines[0]
    assert 'of which' not in lines[0], lines[0]
    assert 'off the roster' not in lines[0], lines[0]


def test_the_three_ratios_are_booked_only_when_both_sides_pass(sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`2.00`, `4.00` and `3.00` for one and eight, which PASS on both sides, and `-` for every other example.

    The times and peaks the ratios divide are still copied into every row, so
    that a reader of the table can see what a side recorded, PASS or not.
    """
    build_corpus(sandbox, monkeypatch)
    write_runtimes(sandbox, monkeypatch, RATIO_STATUSES)
    # The premise: two examples PASS on both sides, and every other one does not on one side at least
    passed = [example for example, pair in RATIO_STATUSES.items() if pair == ('PASS', 'PASS')]
    assert passed == ['fake/one.py', 'fake/eight.py']

    compare_corpus.build()

    # The ratios, booked for the two and `-` for the rest
    _, rows = read_back(compare_corpus.TABLE)
    assert set(rows) == set(RATIO_STATUSES)
    assert {example: {column: row[column] for column in BOOKED} for example, row in rows.items()} == {
        example: BOOKED if example in passed else dict.fromkeys(BOOKED, '-') for example in RATIO_STATUSES
    }
    # The columns they divide, as each side recorded them, on every row
    assert {example: {column: row[column] for column in DIVIDED} for example, row in rows.items()} == dict.fromkeys(
        RATIO_STATUSES, DIVIDED
    )


@pytest.mark.parametrize('key', list(EMPTIES))
def test_a_matlab_empty_reads_at_its_recorded_size_and_class(sandbox: Path, key: str) -> None:
    """Each of EMPTIES reads as an array of no elements, of the size MATLAB recorded, in its order, and of its class."""
    # A capture holding the one empty array, as MATLAB stores it
    size, matlab_class, dtype = EMPTIES[key]
    path = sandbox / 'empty.mat'
    with h5py.File(path, 'w') as handle:
        write_matlab_empty(handle, key, size, matlab_class)

    arrays, block = compare_corpus.load_mat(path)

    # The one key, at the recorded size in its recorded order, of the recorded class, with no element
    assert block is None
    assert set(arrays) == {key}
    assert (arrays[key].shape, arrays[key].dtype, arrays[key].size) == (size, np.dtype(dtype), 0)


def test_the_attribute_and_not_the_dtype_marks_an_empty(sandbox: Path) -> None:
    """A uint64 1x2 array of [0 3] without `MATLAB_empty` reads as that array, beside a 0x3 empty that reads empty.

    MATLAB stores the 1x2 array as a 2x1 dataset whose values are an empty's
    size vector, so only the attribute can tell the two apart.
    """
    # The 1x2 array transposed, as `save -v7.3` stores it, beside the empty
    path = sandbox / 'mixed.mat'
    counts = np.array([[0, 3]], dtype=np.uint64)
    with h5py.File(path, 'w') as handle:
        handle['counts'] = counts.T
        handle['counts'].attrs['MATLAB_class'] = np.bytes_(b'uint64')
        write_matlab_empty(handle, 'n', (0, 3))

    arrays, _ = compare_corpus.load_mat(path)

    # The array reads as its two elements, and the empty as no element
    assert arrays['counts'].shape == (1, 2) and arrays['counts'].dtype == np.uint64
    assert arrays['counts'].tolist() == [[0, 3]]
    assert arrays['n'].shape == (0, 3)


@pytest.mark.parametrize(
    ('python_shape', 'matlab_size', 'verdict'),
    [((0, 0), (0, 0), 'IDENTICAL'), ((0, 3), (0, 3), 'IDENTICAL'), ((3, 0), (0, 3), 'SHAPE_MISMATCH')],
)
def test_an_empty_captured_on_both_sides_is_compared_as_empty(
    sandbox: Path, python_shape: tuple[int, int], matlab_size: tuple[int, int], verdict: str
) -> None:
    """The parallelization benchmarks' 0x0 `n` on both sides reads IDENTICAL, as a 0x3 does; 3x0 beside 0x3 does not.

    Two empty arrays of one size hold the same nothing, a difference of 0.0.
    The third case is a real difference of size, which reading MATLAB's size in
    reverse would hide.
    """
    # Python's empty `n` as the port captures it, and MATLAB's as `save -v7.3` stores it
    py_path, ml_path = sandbox / 'benchmark.npz', sandbox / 'benchmark.mat'
    np.savez_compressed(py_path, n=np.zeros(python_shape))
    with h5py.File(ml_path, 'w') as handle:
        write_matlab_empty(handle, 'n', matlab_size)

    result = compare_corpus.compare_example(py_path, ml_path)

    # IDENTICAL on `n`, its one key, at no difference; or the two sizes named
    assert result['verdict'] == verdict, result
    if verdict == 'IDENTICAL':
        assert (result['max_rel_diff'], result['worst_key'], result['keys_compared']) == ('0.000e+00', 'n', '1')
    else:
        assert result['worst_key'] == f'n{python_shape}vs{matlab_size}', result


@pytest.mark.parametrize(
    ('size', 'matlab_class', 'reason'),
    [((2, 3), 'double', 'has no zero extent'), ((0, 3), 'cell', "MATLAB class 'cell'")],
)
def test_an_empty_that_cannot_be_rebuilt_reads_unreadable(
    sandbox: Path, size: tuple[int, int], matlab_class: str, reason: str
) -> None:
    """A size with no zero extent, or a class no capture holds, books UNREADABLE(matlab) and names why, not a value.

    Rebuilding either would invent elements, or a dtype, that the file does not hold.
    """
    # A Python empty against a MATLAB dataset marked empty that cannot be one, or of a class no capture holds
    py_path, ml_path = sandbox / 'benchmark.npz', sandbox / 'benchmark.mat'
    np.savez_compressed(py_path, n=np.zeros((0, 3)))
    with h5py.File(ml_path, 'w') as handle:
        write_matlab_empty(handle, 'n', size, matlab_class)

    result = compare_corpus.compare_example(py_path, ml_path)

    # The MATLAB side is named, with the key and the reason
    assert result['verdict'] == 'UNREADABLE(matlab)', result
    assert result['worst_key'].startswith('matlab: ValueError: n: ') and reason in result['worst_key'], result


# A capture written by R2025b through spinach_capture.m, zlib-compressed and base64-encoded:
# e00=zeros(0,0), e03=zeros(0,3), e30=zeros(3,0), e204=zeros(2,0,4), ec03=complex(zeros(0,3)),
# el03=false(0,3) and x23=reshape(1:6,2,3), with its provenance block (2026-10-29, sha256 a1b65331...)
MATLAB_WRITTEN_EMPTIES = (
    'eNrtV81O20AQHicBrBAkaHuIetojB0iNE+dPQpAWWioRQG0OqJfUsTdNKieObKeCN6BvwrGPwQP0CfoEPEHp7Ho3iU1rVW0F'
    'Qs1Y2fHMfjM7Ozu76zQbrcPGc1IpFEmz0drs9h26QU4cM+i63qBOXh0enTbKpQ3ywqNmQG3iDuuk1RuTYysgeo1otbpm1I0S'
    '0TW9TA72XhrEt3p0YJKtgqaRAvkZgaTU6ybM6V7pM67ZSvZplguqChlYFWsTshtB62tRWdq/F1wR/ELwy5TUK7wvL/Rrwn8c'
    '13qzv8/QNzGS4+xmQl6dL9l/SQf7jRPGT2P1dpWK4qimCV4MeVHIulbi3Ao7qBPyMz3E+aP+MPDc0Xl75Lmf6NAcWjQcR+Vj'
    'rSpy3LCSFUWZ3SYTnsb65ni2ncLK5e2C8JNSUtxQFX7Scr/F6JGwZuDO928fc6AJeQV7VGjyc7ttOabvM/1j/C3O5MV2xx0H'
    'Z5ATO4bZ5aZ2dDAKzkHEGdqokbwqk0jyievy9uh4T+ERhUTSyesoZ3uxkIyTl8TVUjJORne5mIxbF/xaTcZpMs5sMm5X8FEu'
    'GSfPK205GXeXdZZ+gHV2F/lJP+B9KPOT/0V+0rG1//38EIHPQ+yohcy8jub77B7zszQzL8f90LdM5w7ys8Sx2iQ/4c0ipjmZ'
    'Uyo2x6mc5/ZrZGeSr9IylG4E8HbeqsJO3kzXO9ErSBV8VfAngud3/2XdTW+8vyNZX9P/B9H8fY2tR1yerbfUzBfF7bx9UUL8'
    'peKDBT2gMAATtmELsuCDC2PwUE+hDSPUB4jYxnaA0jP8udgbwCZ0oQ9nqOkhxoMh4n182mjpcizTUiF7KI95L9OZYGProa30'
    'MeDjONh2EEO5fYB9zCcb00MfHe4t2ldAKR6zzyPSwYAyxl2GGr5pOKLOeQdnSVFXRY2N49egiD0W4gyUmZ5JRURWsC0hooJ9'
    'lPMOj5zZMC8Gt+jiU0J9FR8TtUXuj43Hxq9idBbqWcRjPncbIxyjZGFsDKcjahPtNGx19NzCtyrUsTWwNdD3O8j+8TmQmakP'
    'q2d6jOdEvSroceYcwI/8tk0t16byO0+V9xiJ1Fn8rvsB0mYkTg=='
)

# What MATLAB's own load() reported for each variable of that file: size() and class()
MATLAB_LOADED_SIZES = {
    'e00': ((0, 0), np.float64),
    'e03': ((0, 3), np.float64),
    'e30': ((3, 0), np.float64),
    'e204': ((2, 0, 4), np.float64),
    'ec03': ((0, 3), np.float64),
    'el03': ((0, 3), np.bool_),
    'x23': ((2, 3), np.float64),
}

# benchmarks/parallelization_1's MATLAB capture of 2026-10-17, as encoded above (sha256 b1f31f72...)
PARALLELIZATION_1_MATLAB_CAPTURE = (
    'eNrtVM1u00AQnk1bZEWpVOBSOO2RQ5s6dp20lioRaKFITRvRHCouwXE2asCJLdtFlCcob8IDcOgjcObII/AS5dv1OnXSUiEu'
    'HMha3tmZ+eZnd2en1ewcNJ/xRtXmrWZnfTAMxBpvB146COORy18eHJ4065tr/HksvFT0eTh2+bGX8iM/5bUGNx3Xsl3T4ZZp'
    '1fn+7guHJ/6pGHm8VjVNXuW3DcpH6VWL5uOfjs+4s+Xy47JiDIMWaUXfTUau9GiXp/nc/q2mTNMLTb+UcjlTulUtv6/9z+I6'
    'r/f2JPpqZuRxni5mdGV+Zf/l2N9rtiU90fwTTb+VpnFjTZNoOE7jMDrvRnH4QYy9sS+KdWr+YVxGhrJZYTmfVTJjrPhMJnQB'
    'Fcp0nRpZ5ap5SfspsZIyNLSfhd9U9ANtLcGPfn5/V9EZM1qGxqCW6ttdP/CSRMof4r9X2F8/POsF2HGFtiZ2lWs7MYrS8/w9'
    'ZTbG1Dtmk0xW7zyf48OjXYbdG5rnC3efZ77bi6V5Td9WZ5eTvplVuC4X+jFzL7N8se5KhZO+WXeXLMN/ZQn5dEqCRuTRDtWo'
    'TAmFdEYx5IK6FEGeArFDGxRA44MPsE4wS9QI2hFQVbJpmyx8Nm2SA0SIdygwD/Ct39DG0ISw3QDmI3xKHwHWCSQ90LHKS2YV'
    '03sljdRaRpe4gIb0SeU2VJG6yL0K/Gz+Cbx4iOtQHXvog8oMfGRjI68+dFvgZU4WEDXEtiD3lE0NHqS0B72lZFtKvq12Y8Om'
    'p6KY+OsKI2Xb6nOoAc5S/uRKRpOnK88vQtYyQ4H4XaxSSHeAM1W0deBMNTeog5VNrvLsYu3QG/j4m76wWKgT/9SLJa3ovsTg'
    'sdAX0DS7feGHfZG/VyOzx8ueqrfrtmtM1fEv3CC4kw=='
)


def unpack_capture(encoded: str, path: Path) -> Path:
    """Write the .mat that `encoded` holds at `path`."""
    path.write_bytes(zlib.decompress(base64.b64decode(encoded)))
    return path


def test_a_capture_matlab_wrote_reads_at_the_sizes_matlab_reads(sandbox: Path) -> None:
    """Every variable of a file R2025b wrote reads at the size and class MATLAB's own `load` gave it.

    The file is MATLAB's, not a fixture written from a reading of the format,
    and the expected sizes are MATLAB's printout of `size()` after loading it,
    so the order of a recorded size is checked against MATLAB itself. The
    non-empty `x23` holds 1..6 in column-major order, the transpose rule beside it.
    """
    path = unpack_capture(MATLAB_WRITTEN_EMPTIES, sandbox / 'probe.mat')
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith('a1b65331')

    arrays, block = compare_corpus.load_mat(path)

    # Each variable at MATLAB's size and class, the empties with no element
    assert block is not None and block.startswith('schema=1')
    assert {key: (value.shape, value.dtype) for key, value in arrays.items()} == {
        key: (size, np.dtype(dtype)) for key, (size, dtype) in MATLAB_LOADED_SIZES.items()
    }
    assert arrays['x23'].tolist() == [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]


def test_the_parallelization_capture_compares_identical_with_its_python_empty(sandbox: Path) -> None:
    """benchmarks/parallelization_1's own MATLAB capture, beside Python's 0x0 `n`, reads IDENTICAL.

    This is the pair that a reader taking the size as the data books
    SHAPE_MISMATCH `n(0, 0)vs(2,)`, reduced to its one key.
    """
    ml_path = unpack_capture(PARALLELIZATION_1_MATLAB_CAPTURE, sandbox / 'benchmark.mat')
    assert hashlib.sha256(ml_path.read_bytes()).hexdigest().startswith('b1f31f72')
    py_path = sandbox / 'benchmark.npz'
    np.savez_compressed(py_path, n=np.zeros((0, 0)))

    result = compare_corpus.compare_example(py_path, ml_path)

    # IDENTICAL on `n`, the one key, with no difference
    assert result['verdict'] == 'IDENTICAL', result
    assert (result['max_rel_diff'], result['worst_key'], result['keys_compared']) == ('0.000e+00', 'n', '1')
