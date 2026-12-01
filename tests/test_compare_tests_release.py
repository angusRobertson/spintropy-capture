"""`compare_tests.py`'s `matlab_release` column: which MATLAB ran the oracle suite.

WHY THIS TEST EXISTS. `Validation/test_parity.tsv` joins a MATLAB run of
upstream's oracle suite with a Python run of the port, and the column says
which MATLAB that was. R2025b runs Spinach only because `spinach_fix_path.m`
answers upstream's R2026a release check, so a verdict from R2025b is a verdict
on R2025b plus a shim. The corpus ledgers record the release in field 13
(`R2026a`, `R2025b+shim`, or `-` when MATLAB died before saying), and
`Validation/matlab_runtimes.tsv` carries it as `matlab_release`. The column
puts the same label into the physics table:

  * `run_test_parity.m` writes `matlab_release`, the release MATLAB reports,
    and `release_shim`, whether the shim answered, beside `tests`;
  * `compare_tests.release_label()` composes the label from the two, and
    `build()` gives it to every row with a MATLAB side, in the LAST column;
  * the published PHYSICS_PARITY.md is rendered from a named set of columns,
    so it renders the same page from a table with the column or without it.

The numbered assertions are the column's specification:

  (1) a recording with matlab_release 'R2025b' and release_shim true labels
      every row with a MATLAB side 'R2025b+shim', and the Python-only row '-';
  (2) 'R2026a' with release_shim false labels them 'R2026a';
  (3) a recording without the two fields labels every row '-';
  (4) a release that is not R<year>a or R<year>b in full ('R2025b Update 5',
      a tab inside the value), a shim that is not a boolean (1, 'true'), and
      one field without the other each raise ValueError;
  (5) write_table() writes the fourteen earlier columns first, in their order,
      and matlab_release last;
  (6) release_label()'s answer for an R2025b run under the shim is a value the
      runtime table already carries;
  (7) PHYSICS_PARITY.md renders from a table without matlab_release, and
      adding the column, with any values, changes no byte of the page. The
      page's renderer does not ship with these scripts, so (7) is tested
      beside it, not here.

The tests named `test_change_field_*` go beyond the list, to what the column
itself requires: report() prints the release on one line before the counts,
and run_test_parity.m writes the two fields under the names release_label()
reads. (4) also refuses three values beyond the list, by the same composition
rule: a trailing newline, the composed label 'R2025b+shim' given as the
release, and a release that is not a string.

WHAT THE ASSERTIONS REST ON. (1) to (4) on the composition rule the
specification states and on JSON's own types: a recording is written with
json.dumps and read back by build(), so a MATLAB logical, which jsonencode
writes as true, reaches release_label() as a bool, and the number 1 does not.
(5) on the header as it stood without the column: the fourteen names of the
header line of Validation/test_parity.tsv. (6) on a record kept independently
of compare_tests.py: the runtime table's matlab_release column, written from
ledger field 13 by the sweeps. It is read from this repository, never from
B1_TEST_ROOT, which holds only scripts/. The dash is left out of the set,
because it is the absence of a release rather than a spelling of one.

NOTHING HERE WRITES OUTSIDE tmp/. Every fixture sits under a fresh
`tempfile.mkdtemp(dir=ROOT / 'tmp')`, never under /tmp, and the module global
that names the tracked table is monkeypatched into it, so
Validation/test_parity.tsv is never written.

WHICH SCRIPTS ARE UNDER TEST. `scripts/compare_tests.py` and the two MATLAB
files under `scripts/matlab_benchmarks/` of the repository named by the
environment variable B1_TEST_ROOT, by default this one; a mutation run points
it at a private copy of the tree. Run this file in a pytest process of its own
when B1_TEST_ROOT is set: compare_tests is imported by name, and the
module-level check below refuses to collect if a module of that name was
already imported from another root.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from _paths import ROOT

#: The repository whose scripts/ is under test: this one, or a private tree.
SCRIPTS_ROOT = Path(os.path.abspath(os.environ.get('B1_TEST_ROOT', str(ROOT))))

#: The files this module reads from that repository's scripts/.
UNDER_TEST = (
    'compare_tests.py',
    'matlab_benchmarks/run_test_parity.m',
    'matlab_benchmarks/spinach_fix_path.m',
)

# A root without them is refused at collection, rather than tested in part
for relative in UNDER_TEST:
    if not (SCRIPTS_ROOT / 'scripts' / relative).is_file():
        raise RuntimeError(f'B1_TEST_ROOT={SCRIPTS_ROOT} holds no scripts/{relative} to test')

# Its scripts/ first on the path, so that the import below takes its copy
sys.path.insert(0, str(SCRIPTS_ROOT / 'scripts'))

# The script under test
import compare_tests as ct  # noqa: E402

# A compare_tests imported earlier in the same session from another root would
# be served from the cache in place of the one named, and a mutation run would
# then test the unmutated script and record a survivor that never ran.
if Path(str(ct.__file__)).parent != SCRIPTS_ROOT / 'scripts':
    raise RuntimeError(
        f'{ct.__name__} was imported from {ct.__file__}, not from {SCRIPTS_ROOT / "scripts"}: '
        'run this file in a pytest process of its own when B1_TEST_ROOT is set'
    )

#: What a row reads when it has no release: no MATLAB side, or a recording made
#: before the two fields existed. The runtime table writes the same dash for a
#: MATLAB that died before reporting its release.
NO_LABEL = '-'

#: The table's fourteen columns without matlab_release, in their order: the header line of
#: Validation/test_parity.tsv without the column.
TODAYS_COLUMNS = (
    'test',
    'matlab_id',
    'matlab_status',
    'python_status',
    'verdict',
    'max_divergence',
    'worst_check',
    'checks_compared',
    'checks_matlab_only',
    'checks_python_only',
    'matlab_s',
    'python_s',
    'matlab_error',
    'python_error',
)

#: The fixture recordings' tests: two that both languages ran, one only Python ran.
IN_BOTH = ('test_in_both_a', 'test_in_both_b')
PYTHON_ONLY = 'test_in_python_only'

#: run_test_parity.m's payload statement, as the specification gives it.
PAYLOAD = (
    "payload = struct('matlab_release', char(matlabRelease.Release), 'release_shim', shim_active, "
    "'tests', {results(:)});"
)

#: A line of report()'s per-language counts, such as 'MATLAB  MISSING 1  PASS 2'.
COUNTS_LINE = re.compile(r'^(MATLAB|PYTHON)\s.*\b(PASS|FAIL|SKIP|XFAIL|XPASS|MISSING) \d+')


@pytest.fixture
def work() -> Iterator[Path]:
    """An empty directory under `tmp/`, removed afterwards."""
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=scratch, prefix='compare-tests-release-'))
    yield path
    shutil.rmtree(path)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


# ----------------------------------------------------------------------------
# The recordings: run_test_parity.m's JSON and spintropy._testrecord's
# ----------------------------------------------------------------------------


def matlab_test(key: str) -> dict[str, Any]:
    """One test as run_test_parity.m records it: passed, with one test_close check."""
    return {
        'key': key,
        'id': f'kernel/{key}',
        'name': key,
        'status': 'PASS',
        'elapsed_s': 1.25,
        'error': '',
        'exception': '',
        'messages': [f'PASS: {key} trace, error=1.000e-12, tolerance=1.000e-09 -- the trace is exact'],
        'failures': [],
    }


def python_test(key: str) -> dict[str, Any]:
    """One test as spintropy._testrecord records it: passed, with the same check."""
    return {
        'key': key,
        'nodeid': f'src/spintropy/tests/kernel/{key}.py::{key}',
        'status': 'PASS',
        'elapsed_s': 0.5,
        'error': '',
        'checks': [
            {
                'kind': 'close',
                'label': f'{key} trace',
                'why': 'the trace is exact',
                'status': 'PASS',
                'error_norm': 1.0e-12,
                'limit': 1.0e-9,
                'detail': '',
                'note': '',
            }
        ],
    }


def matlab_recording(**fields: Any) -> dict[str, Any]:
    """run_test_parity.m's JSON: the release fields given, if any, beside the tests both languages ran."""
    return {**fields, 'tests': [matlab_test(key) for key in IN_BOTH]}


def python_recording() -> dict[str, Any]:
    """spintropy._testrecord's JSON: all three tests."""
    return {'tests': [python_test(key) for key in (*IN_BOTH, PYTHON_ONLY)]}


def built_rows(work: Path, recording: dict[str, Any]) -> dict[str, dict[str, str]]:
    """compare_tests.build() over this MATLAB recording and the Python one, keyed by test, both through JSON."""
    matlab_json = write(work / 'matlab.json', json.dumps(recording))
    python_json = write(work / 'python.json', json.dumps(python_recording()))
    return {row['test']: row for row in ct.build(matlab_json, python_json)}


def labels(rows: dict[str, dict[str, str]]) -> dict[str, str]:
    return {test: row['matlab_release'] for test, row in rows.items()}


#: The rows of (1): every row with a MATLAB side carries the shimmed label.
SHIMMED_LABELS = {'test_in_both_a': 'R2025b+shim', 'test_in_both_b': 'R2025b+shim', 'test_in_python_only': NO_LABEL}


# ----------------------------------------------------------------------------
# (1) to (3): the label each row carries
# ----------------------------------------------------------------------------


def test_1_a_recording_under_the_shim_labels_every_row_with_a_matlab_side(work: Path) -> None:
    rows = built_rows(work, matlab_recording(matlab_release='R2025b', release_shim=True))
    assert labels(rows) == SHIMMED_LABELS


def test_2_a_recording_without_the_shim_labels_them_with_the_release_alone(work: Path) -> None:
    rows = built_rows(work, matlab_recording(matlab_release='R2026a', release_shim=False))
    assert labels(rows) == {'test_in_both_a': 'R2026a', 'test_in_both_b': 'R2026a', 'test_in_python_only': NO_LABEL}


def test_3_a_recording_made_before_the_fields_existed_labels_every_row_with_a_dash(work: Path) -> None:
    rows = built_rows(work, matlab_recording())
    assert labels(rows) == {test: NO_LABEL for test in (*IN_BOTH, PYTHON_ONLY)}


# ----------------------------------------------------------------------------
# (4): a label the table could not trust is refused
# ----------------------------------------------------------------------------

#: Both fields present, and wrong: (matlab_release, release_shim). The first four
#: are the list's in (4); the last three follow from the composition rule.
WRONG_VALUES = {
    'update-suffix': ('R2025b Update 5', True),
    'tab-inside': ('R2025b\tUpdate 5', True),
    'shim-of-1': ('R2025b', 1),
    'shim-of-string-true': ('R2025b', 'true'),
    'trailing-newline': ('R2025b\n', False),
    'composed-label-as-release': ('R2025b+shim', True),
    'release-not-a-string': (None, False),
}


@pytest.mark.parametrize(('release', 'shim'), list(WRONG_VALUES.values()), ids=list(WRONG_VALUES))
def test_4_a_release_or_a_shim_of_the_wrong_form_is_refused(work: Path, release: Any, shim: Any) -> None:
    expected = re.escape(
        f'the MATLAB recording names matlab_release={release!r} release_shim={shim!r}; '
        'expected R<year>a or R<year>b and a boolean'
    )

    # Handed to the function directly, and arriving through JSON as build() reads it
    with pytest.raises(ValueError, match=expected):
        ct.release_label({'matlab_release': release, 'release_shim': shim})
    with pytest.raises(ValueError, match=expected):
        built_rows(work, matlab_recording(matlab_release=release, release_shim=shim))


@pytest.mark.parametrize(
    'fields', [{'matlab_release': 'R2025b'}, {'release_shim': True}], ids=['release-alone', 'shim-alone']
)
def test_4_one_field_without_the_other_is_refused(work: Path, fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ct.release_label(fields)
    with pytest.raises(ValueError):
        built_rows(work, matlab_recording(**fields))


# ----------------------------------------------------------------------------
# (5): the column is appended, so that no column moves
# ----------------------------------------------------------------------------


def test_5_write_table_puts_matlab_release_last_after_todays_fourteen_columns(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = built_rows(work, matlab_recording(matlab_release='R2025b', release_shim=True))
    table = work / 'test_parity.tsv'
    monkeypatch.setattr(ct, 'TABLE', table)
    ct.write_table(list(rows.values()))

    # The header, then every row: fifteen fields, the label in the last
    header, *body = table.read_text(encoding='utf-8').splitlines()
    assert header.split('\t') == [*TODAYS_COLUMNS, 'matlab_release']
    written = {fields[0]: fields for fields in (line.split('\t') for line in body)}
    assert {test: len(fields) for test, fields in written.items()} == {test: 15 for test in SHIMMED_LABELS}
    assert {test: fields[-1] for test, fields in written.items()} == SHIMMED_LABELS


# ----------------------------------------------------------------------------
# (6): the label is spelt as the runtime table spells it
# ----------------------------------------------------------------------------


def runtime_table_releases() -> set[str]:
    """The releases Validation/matlab_runtimes.tsv records, without the dash of a MATLAB that never said."""
    lines = (ROOT / 'Validation' / 'matlab_runtimes.tsv').read_text(encoding='utf-8').splitlines()
    column = lines[0].split('\t').index('matlab_release')
    return {line.split('\t')[column] for line in lines[1:] if line} - {NO_LABEL}


def test_6_the_label_of_an_r2025b_run_under_the_shim_is_one_the_runtime_table_carries() -> None:
    releases = runtime_table_releases()
    assert releases, 'the runtime table records no release at all, so there is nothing to tie the label to'
    assert ct.release_label({'matlab_release': 'R2025b', 'release_shim': True}) in releases


# ----------------------------------------------------------------------------
# Beyond the list, from what the column requires: report()'s release line
# ----------------------------------------------------------------------------


def report_lines(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], rows: Iterable[dict[str, str]]
) -> list[str]:
    """What report() prints for these rows, with the table it names pointed into the scratch directory."""
    monkeypatch.setattr(ct, 'ROOT', work)
    monkeypatch.setattr(ct, 'TABLE', work / 'test_parity.tsv')
    capsys.readouterr()
    ct.report(list(rows))
    return capsys.readouterr().out.splitlines()


def release_line(lines: list[str]) -> str:
    """The one 'MATLAB release:' line, which must come before the first line of counts."""
    found = [n for n, line in enumerate(lines) if line.startswith('MATLAB release:')]
    assert len(found) == 1, lines
    counts = [n for n, line in enumerate(lines) if COUNTS_LINE.match(line) and not line.startswith('MATLAB release:')]
    assert counts, lines
    assert found[0] < counts[0], lines
    return lines[found[0]]


def test_change_field_report_prints_the_one_release_before_the_counts(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = built_rows(work, matlab_recording(matlab_release='R2025b', release_shim=True))
    assert release_line(report_lines(work, monkeypatch, capsys, rows.values())) == 'MATLAB release: R2025b+shim'


def test_change_field_report_prints_a_dash_when_no_row_with_a_matlab_side_has_a_release(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A recording made before the fields existed
    rows = built_rows(work, matlab_recording())
    assert release_line(report_lines(work, monkeypatch, capsys, rows.values())) == 'MATLAB release: -'

    # A recording with the fields and no MATLAB test, so that every row is Python's alone
    rows = built_rows(work, {'matlab_release': 'R2025b', 'release_shim': True, 'tests': []})
    assert release_line(report_lines(work, monkeypatch, capsys, rows.values())) == 'MATLAB release: -'


def test_change_field_report_prints_differing_releases_sorted_and_comma_joined(
    work: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The later release first, so that the order printed is not the order met
    current = list(built_rows(work, matlab_recording(matlab_release='R2026a', release_shim=False)).values())
    shimmed = list(built_rows(work, matlab_recording(matlab_release='R2025b', release_shim=True)).values())
    lines = report_lines(work, monkeypatch, capsys, current + shimmed)
    assert release_line(lines) == 'MATLAB release: R2025b+shim, R2026a'


# ----------------------------------------------------------------------------
# Beyond the list, from what the column requires: the producer of the two fields
# ----------------------------------------------------------------------------


def matlab_statement(path: Path, opening: str) -> str:
    """The one statement of a .m file that begins `opening`, its continuations joined and its spacing collapsed."""
    lines = path.read_text(encoding='utf-8').splitlines()
    starts = [n for n, line in enumerate(lines) if line.strip().startswith(opening)]
    assert len(starts) == 1, f'{path} has {len(starts)} statements beginning {opening!r}'

    # A MATLAB statement continues onto the next line after a trailing '...'
    parts = []
    n = starts[0]
    while lines[n].strip().endswith('...'):
        parts.append(lines[n].strip().removesuffix('...'))
        n += 1
    parts.append(lines[n].strip())
    return ' '.join(' '.join(parts).split())


def test_change_field_run_test_parity_m_writes_the_two_fields_release_label_reads() -> None:
    driver = SCRIPTS_ROOT / 'scripts' / 'matlab_benchmarks' / 'run_test_parity.m'
    assert matlab_statement(driver, 'payload = struct(') == PAYLOAD
    assert matlab_statement(driver, 'shim_active = ') == 'shim_active = spinach_fix_path();'

    # The value it stores is what spinach_fix_path.m returns
    fix_path = SCRIPTS_ROOT / 'scripts' / 'matlab_benchmarks' / 'spinach_fix_path.m'
    assert fix_path.read_text(encoding='utf-8').splitlines()[0] == 'function shim_active = spinach_fix_path()'
