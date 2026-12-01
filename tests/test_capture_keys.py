"""capture_keys.py drops a key the .m holds a cell in, and no OK row of the manifest keys one.

WHY THIS TEST EXISTS. The MATLAB capture hook refuses anything that is not
numeric or logical, while the Python hook stacks a list of equal arrays, so a
manifest key that names a MATLAB cell fails the MATLAB side at its last line,
after the whole simulation has run. A one-off sweep lost two MATLAB sides that
way, both booked OK by a builder with no cell detection: nmr_spen/conv_test
("sig_ints is not numeric") and spin_chemistry/singlet_yield_anisotropy_3
("yields is not numeric").

FOUR KINDS OF CASE.
  - Fixture trees. build() runs over a one-example corpus in tmp_path. Each of
    the four forms that show a cell -- `x = cell(...)`, `x = {...}`, `x{...}`
    and `cell2mat(x)` -- is the only evidence in its .m, and the key must come
    out of `keys` and into `dropped` as `x:cell`. Then the lines a lexer must
    not read as a cell: a label, a comment, a string after a space or a
    transpose, a longer name, a field of a struct, a comparison.
  - A read-only scan of the real tree. Every key of every OK row of the
    manifest is looked up in its .m by this module's own reading of the four
    forms, written apart from the script's. A key with a cell index,
    `levels{2}`, names a numeric element that the hook takes, so it is not
    looked up.
  - MATLAB as the oracle, so that no expected value rests on anyone's reading
    of MATLAB: the two keys the hook refused in the sweep, derived again from
    their real .py and .m; fixture texts that MATLAB itself ran through the
    real hook, each key to be dropped exactly where the hook refused it; and
    every value MATLAB's own captures hold, none of which may be read as a
    cell.
  - The RANDOM list, Validation/corpus/nondeterministic_examples.txt. An
    example it names is booked RANDOM, and build() stops when the list is
    missing: read as empty, a missing list would book every example whose
    result follows a random draw by its keys alone, OK wherever it had some,
    with nothing said.

WHICH CODE AND WHICH MANIFEST. The script is loaded from the path in the
environment variable CAPTURE_KEYS_SCRIPT, by default this repository's
scripts/capture_keys.py, and the scan reads the manifest at
CAPTURE_KEYS_MANIFEST, by default Validation/corpus/capture_keys.tsv. Pointing
either at an earlier commit's copy is how the cases are shown to fail without
cell detection. The roster and the .m files are always this repository's, and
the tree is never written: build() writes only into tmp_path.

It is a test of the capture harness, not of the package: it imports a harness
script and reads Validation/ and Spinach-main-live/.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

from _paths import MATLAB_EXAMPLES, ROOT

#: The script under test: this repository's, or the copy CAPTURE_KEYS_SCRIPT names.
SCRIPT = Path(os.environ.get('CAPTURE_KEYS_SCRIPT', str(ROOT / 'scripts' / 'capture_keys.py'))).resolve()

#: The manifest the scan reads: this repository's, or the copy CAPTURE_KEYS_MANIFEST names.
MANIFEST = Path(
    os.environ.get('CAPTURE_KEYS_MANIFEST', str(ROOT / 'Validation' / 'corpus' / 'capture_keys.tsv'))
).resolve()

#: The corpus roster, whose second column names each example's .m.
ROSTER = ROOT / 'Validation' / 'corpus' / 'roster.txt'

# The script imports corpus from scripts/lib/, and a copy kept elsewhere has no lib/ beside it
sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))

# Loaded under a name of its own, so that no other import of the script can be served in its place
_spec = importlib.util.spec_from_file_location('capture_keys_under_test', SCRIPT)
assert _spec is not None and _spec.loader is not None, f'cannot load {SCRIPT}'
capture_keys = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = capture_keys
_spec.loader.exec_module(capture_keys)

#: The fixture example's path, in both trees and in the roster.
EXAMPLE = 'demo/example.py'

#: A Python example that plots two quantities, `grid_sizes` and `sig_ints`, both bound in it.
PYTHON_TWO_KEYS = """\
import matplotlib.pyplot as plt


def example():
    grid_sizes = [1, 2]
    sig_ints = [[1.0], [2.0]]
    plt.plot(grid_sizes, sig_ints)
"""

#: Each form that shows a cell, as the only evidence in its .m that `sig_ints` holds one.
CELL_FORMS = [
    pytest.param('grid_sizes=[1 2];\nsig_ints=cell(2,1);', id='cell-constructor'),
    pytest.param('grid_sizes=[1 2];\nsig_ints={[1 2],[3 4]};', id='brace-literal'),
    pytest.param('[sig_ints,grid_sizes]=simulate();\nfirst_row=sig_ints{1};', id='brace-index'),
    pytest.param('[sig_ints,grid_sizes]=simulate();\nplot(grid_sizes,cell2mat(sig_ints));', id='cell2mat'),
]

#: Lines that mention `sig_ints` beside a brace or a cell without making it one; `sig_ints` is numeric throughout.
NOT_CELLS = [
    pytest.param("title('sig_ints{1}');", id='label'),
    pytest.param('% sig_ints{1} would be a cell', id='comment-line'),
    pytest.param('grid_sizes=[1 2]; % sig_ints=cell(2,1);', id='trailing-comment'),
    pytest.param("disp(['rows ' 'sig_ints{1}']);", id='string-after-a-space'),
    pytest.param("rows=grid_sizes'; label='sig_ints{1}';", id='string-after-a-transpose'),
    pytest.param("label='it''s sig_ints{1}';", id='doubled-quote'),
    pytest.param('label="sig_ints{1}";', id='double-quoted'),
    pytest.param('total=grid_sizes(1)+ ... sig_ints{1}\n      grid_sizes(2);', id='continuation-tail'),
    pytest.param('other_sig_ints{1}=2;\nsig_ints_all={};', id='longer-names'),
    pytest.param('parameters.sig_ints={1};', id='field-of-a-struct'),
    pytest.param('matched=(sig_ints=={0});', id='comparison'),
]


@pytest.fixture
def demo_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A one-example corpus in tmp_path, with every path the script reads pointed into it."""
    # The two trees, the roster row that pairs them, and an empty RANDOM list
    examples = tmp_path / 'src' / 'spintropy' / 'examples'
    matlab = tmp_path / 'Spinach-main-live' / 'examples'
    tables = tmp_path / 'Validation' / 'corpus'
    for directory in (examples / 'demo', matlab / 'demo', tables):
        directory.mkdir(parents=True)
    (tables / 'roster.txt').write_text(f'{EXAMPLE}\t{EXAMPLE}\n')
    (tmp_path / 'nondeterministic_examples.txt').write_text('')

    # Every module path the script reads or writes, in the fixture tree
    monkeypatch.setattr(capture_keys, 'ROOT', tmp_path)
    monkeypatch.setattr(capture_keys, 'EXAMPLES', examples)
    monkeypatch.setattr(capture_keys, 'MATLAB', matlab)
    monkeypatch.setattr(capture_keys, 'ROSTER', tables / 'roster.txt')
    monkeypatch.setattr(capture_keys, 'TABLE', tables / 'capture_keys.tsv')
    monkeypatch.setattr(capture_keys, 'NONDET', tmp_path / 'nondeterministic_examples.txt')
    monkeypatch.setattr(capture_keys, 'OVERRIDES', tables / 'capture_keys.overrides.tsv')
    return tmp_path


def build_row(demo_tree: Path, python_source: str, matlab_body: str) -> dict[str, str]:
    """The manifest row build() writes for one example: its .py as given, its .m a function around matlab_body."""
    return build_row_from_m(demo_tree, python_source, f'function example()\n{matlab_body}\nend\n')


def build_row_from_m(demo_tree: Path, python_source: str, matlab_source: str) -> dict[str, str]:
    """The manifest row build() writes for one example whose .py and .m are both given whole."""
    # The example in both trees
    (demo_tree / 'src' / 'spintropy' / 'examples' / EXAMPLE).write_text(python_source)
    (demo_tree / 'Spinach-main-live' / 'examples' / 'demo' / 'example.m').write_text(matlab_source)

    # The table build() writes holds a header and this example's row
    capture_keys.build()
    lines = (demo_tree / 'Validation' / 'corpus' / 'capture_keys.tsv').read_text().splitlines()
    assert len(lines) == 2, lines
    return dict(zip(lines[0].split('\t'), lines[1].split('\t')))


@pytest.mark.parametrize('matlab_body', CELL_FORMS)
def test_a_key_the_m_holds_a_cell_in_is_dropped_as_a_cell(demo_tree: Path, matlab_body: str) -> None:
    """Each form alone moves `sig_ints` from keys to dropped, marked as a cell, and leaves the numeric key."""
    row = build_row(demo_tree, PYTHON_TWO_KEYS, matlab_body)
    assert (row['status'], row['keys'], row['basis'], row['dropped']) == ('OK', 'grid_sizes', 'plot', 'sig_ints:cell')


@pytest.mark.parametrize('confusable_line', NOT_CELLS)
def test_a_cell_only_in_a_string_a_comment_or_another_name_drops_nothing(demo_tree: Path, confusable_line: str) -> None:
    """A numeric `sig_ints` stays a key whatever its .m writes beside it in strings, comments and other names."""
    matlab_body = f'grid_sizes=[1 2];\nsig_ints=zeros(2,1);\n{confusable_line}'
    row = build_row(demo_tree, PYTHON_TWO_KEYS, matlab_body)
    assert (row['status'], row['keys'], row['dropped']) == ('OK', 'grid_sizes,sig_ints', '-')


def test_an_example_that_shows_only_cells_is_put_to_review(demo_tree: Path) -> None:
    """With its one shown quantity a cell, the row keeps no key and asks for a human, as for a renamed one."""
    python_source = PYTHON_TWO_KEYS.replace('plt.plot(grid_sizes, sig_ints)', 'plt.plot(sig_ints)')
    row = build_row(demo_tree, python_source, 'sig_ints=cell(2,1);')
    assert (row['status'], row['keys'], row['basis'], row['dropped']) == ('REVIEW', '-', '-', 'sig_ints:cell')


def test_a_field_path_the_m_holds_a_cell_in_is_dropped_as_a_cell(demo_tree: Path) -> None:
    """A dotted key is a field path, and a field that holds a cell is dropped like a name that does."""
    python_source = """\
import matplotlib.pyplot as plt


def example():
    grid = {'betas': [0.1, 0.2], 'weights': [0.5, 0.5]}
    spectrum = [1.0, 2.0]
    plt.plot(grid['betas'], spectrum)
    plt.plot(grid['weights'], spectrum)
"""
    matlab_body = "grid.betas={0.1,0.2};\ngrid.weights=[0.5 0.5];\ngrid.labels={'a','b'};\nspectrum=[1 2];"
    row = build_row(demo_tree, python_source, matlab_body)
    assert (row['keys'], row['dropped']) == ('spectrum,grid.weights', 'grid.betas:cell')


def test_the_sweeps_two_failures_are_read_as_cells_from_their_real_m() -> None:
    """matlab_cells() on the two .m files whose MATLAB sides the hook refused: each cell found, no number."""
    # conv_test builds sig_ints with cell() and fills it with braces; D, T and the axes are numeric
    conv_test = capture_keys.matlab_cells(MATLAB_EXAMPLES / 'nmr_spen' / 'conv_test.m')
    assert 'sig_ints' in conv_test
    assert not {'D', 'T', 'grid_sizes', 'grad_amps', 'ideal_curve', 'stencil_sizes'} & conv_test

    # singlet_yield_anisotropy_3 gets yields from powder() and shows it is a cell only through cell2mat
    singlet = capture_keys.matlab_cells(MATLAB_EXAMPLES / 'spin_chemistry' / 'singlet_yield_anisotropy_3.m')
    assert 'yields' in singlet
    assert 'grid.betas' not in singlet


def test_an_override_naming_cell_elements_is_kept_as_written(demo_tree: Path) -> None:
    """The remedy for a cell is its elements, by hand: an override's keys pass through unfiltered."""
    overrides = (
        'example\tkeys\twhy\n' + f'{EXAMPLE}\tgrid_sizes,sig_ints{{1}},sig_ints{{2}}\tthe elements are numeric\n'
    )
    (demo_tree / 'Validation' / 'corpus' / 'capture_keys.overrides.tsv').write_text(overrides)
    row = build_row(demo_tree, PYTHON_TWO_KEYS, 'grid_sizes=[1 2];\nsig_ints=cell(2,1);')
    assert (row['status'], row['keys'], row['basis'], row['dropped']) == (
        'OK',
        'grid_sizes,sig_ints{1},sig_ints{2}',
        'override',
        '-',
    )


# --- The RANDOM list: an example it names is booked RANDOM, and a missing list stops the build ---

#: A .m body that binds both names PYTHON_TWO_KEYS plots to numbers, so that off the RANDOM list the row is OK.
MATLAB_TWO_NUMERIC_KEYS = 'grid_sizes=[1 2];\nsig_ints=zeros(2,1);'


def test_an_example_the_random_list_names_is_booked_random(demo_tree: Path) -> None:
    """One example, OK while the list is empty and RANDOM once the list names it: the list alone decides."""
    assert build_row(demo_tree, PYTHON_TWO_KEYS, MATLAB_TWO_NUMERIC_KEYS)['status'] == 'OK'

    # The same example, named by the list between two blank lines, which are not entries
    (demo_tree / 'nondeterministic_examples.txt').write_text(f'\n{EXAMPLE}\n\n')
    assert capture_keys.nondeterministic() == {EXAMPLE}
    assert build_row(demo_tree, PYTHON_TWO_KEYS, MATLAB_TWO_NUMERIC_KEYS)['status'] == 'RANDOM'


def test_a_missing_random_list_stops_the_build_and_names_the_file(demo_tree: Path) -> None:
    """With the list gone build() exits naming it, and writes no manifest that books the list's examples OK."""
    # The example in both trees, so that a build which read the missing list as empty would finish and book it OK
    (demo_tree / 'src' / 'spintropy' / 'examples' / EXAMPLE).write_text(PYTHON_TWO_KEYS)
    (demo_tree / 'Spinach-main-live' / 'examples' / 'demo' / 'example.m').write_text(
        f'function example()\n{MATLAB_TWO_NUMERIC_KEYS}\nend\n'
    )
    random_list = demo_tree / 'nondeterministic_examples.txt'
    random_list.unlink()

    # Refused before any row is built: the message names the file, and no table is written
    with pytest.raises(SystemExit) as refusal:
        capture_keys.build()
    assert str(random_list) in str(refusal.value.code), refusal.value.code
    assert not (demo_tree / 'Validation' / 'corpus' / 'capture_keys.tsv').exists()


def test_the_random_list_is_in_the_corpus_folder_and_holds_only_example_paths() -> None:
    """The script reads the list beside the roster, and every line of the tracked one is a .py path."""
    # The script's own constant, under the script's own root
    in_corpus = Path('Validation') / 'corpus' / 'nondeterministic_examples.txt'
    assert capture_keys.NONDET == capture_keys.ROOT / in_corpus

    # The reader takes every line that is not blank as an example, so a header or a comment would be one
    entries = [line.strip() for line in (ROOT / in_corpus).read_text().splitlines() if line.strip()]
    assert entries, f'{ROOT / in_corpus} names no example'
    not_paths = [entry for entry in entries if not re.fullmatch(r'[\w/]+\.py', entry)]
    assert not not_paths, f'{ROOT / in_corpus} holds lines that are not example paths: {not_paths}'


# --- The scan of the real manifest, by a reading of the .m written apart from the script's ---

#: A quoted string, opened where MATLAB opens one: a single quote directly after a value is a transpose instead.
QUOTED = re.compile(r"(?<![\w)\]}.'])'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")

#: A comment, or the text after a continuation, once the strings are gone.
NOT_CODE = re.compile(r'%.*|\.\.\..*')

#: A key that names an element of a cell, `levels{2}` or `answers{2}.obs`: numeric, so the hook takes it.
ELEMENT = re.compile(r'\{[1-9][0-9]*\}')


def code_of(matlab_source: str) -> str:
    """The .m's code: on each line every quoted string emptied, then a comment or a continuation's tail cut."""
    return '\n'.join(NOT_CODE.sub('', QUOTED.sub("''", line)) for line in matlab_source.splitlines())


def held_in_a_cell(code: str, key: str) -> bool:
    """Whether the code builds a cell into the name or field path `key`, or uses it as one."""
    # The key whole, never the tail of a longer name or path
    name = r'(?<![\w.])' + re.escape(key)
    forms = (
        name + r'\{',
        r'\bcell2mat\s*\(\s*' + re.escape(key) + r'(?![\w.])',
        name + r'\s*=\s*(?:cell\s*\(|\{)',
    )
    return any(re.search(form, code) for form in forms)


def counterparts() -> dict[str, Path]:
    """Each roster row's .m, by its .py path: the roster's second column, suffix swapped."""
    # Both columns carry the .py suffix, and a blank line is not a row
    rows = {}
    for line in ROSTER.read_text().splitlines():
        if not line.strip():
            continue
        python_path, matlab_path = line.split('\t')
        rows[python_path] = MATLAB_EXAMPLES / (matlab_path[: -len('.py')] + '.m')
    return rows


def ok_rows() -> list[dict[str, str]]:
    """The manifest's OK rows, derived and overridden alike."""
    # The header names the columns of every row after it
    lines = MANIFEST.read_text().splitlines()
    header = lines[0].split('\t')
    rows = [dict(zip(header, line.split('\t'))) for line in lines[1:] if line.strip()]
    return [row for row in rows if row['status'] == 'OK']


def test_the_scan_reads_a_cell_and_skips_its_elements() -> None:
    """The scan's own reading, on the real singlet_yield_anisotropy_3.m: `yields` is a cell, `yields{1}` is skipped."""
    code = code_of((MATLAB_EXAMPLES / 'spin_chemistry' / 'singlet_yield_anisotropy_3.m').read_text())
    assert held_in_a_cell(code, 'yields')
    assert not held_in_a_cell(code, 'grid.betas')
    assert ELEMENT.search('yields{1}')
    assert not ELEMENT.search('grid.betas')


def test_no_ok_row_keys_a_matlab_cell() -> None:
    """Every key of every OK row, bar a cell element, names something its .m does not hold in a cell."""
    matlab_files = counterparts()
    rows = ok_rows()

    # A scan that read nothing would pass; the manifest holds over 600 OK rows, so 500 is a safe floor
    assert len(rows) > 500, f'{MANIFEST} has only {len(rows)} OK rows'

    # Every key, whole-cell names only, against its own .m
    offenders = []
    for row in rows:
        matlab_file = matlab_files.get(row['example'])
        assert matlab_file is not None, f'{row["example"]}: OK in {MANIFEST}, and not on the roster'
        assert matlab_file.is_file(), f'{row["example"]}: OK, and no .m at {matlab_file}'
        code = code_of(matlab_file.read_text(errors='replace'))
        for key in row['keys'].split(','):
            if not ELEMENT.search(key) and held_in_a_cell(code, key):
                offenders.append(f'{row["example"]}: {key} ({row["basis"]})')
    assert not offenders, f'{len(offenders)} OK keys name a MATLAB cell:\n' + '\n'.join(offenders)


# --- MATLAB as the oracle: what the real hook did, measured, not what this file or the script reads ---

#: The MATLAB sides of a one-off sweep that the hook refused for a cell, in MATLAB's words
#: ("spinach_capture: sig_ints is not numeric", "spinach_capture: yields is not numeric"), from the two runs'
#: error logs.
REFUSED_IN_THE_SWEEP = {
    'nmr_spen/conv_test.py': 'sig_ints',
    'spin_chemistry/singlet_yield_anisotropy_3.py': 'yields',
}


def test_the_keys_matlabs_hook_refused_in_the_sweep_are_derived_as_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build() over the two real examples, with no override and no RANDOM list, keys neither name MATLAB refused."""
    # Their real roster rows, the real .py and .m trees, and every file build() writes or reads besides in tmp_path
    roster_rows = [line for line in ROSTER.read_text().splitlines() if line.split('\t')[0] in REFUSED_IN_THE_SWEEP]
    assert len(roster_rows) == len(REFUSED_IN_THE_SWEEP), roster_rows
    (tmp_path / 'roster.txt').write_text('\n'.join(roster_rows) + '\n')
    (tmp_path / 'nondeterministic_examples.txt').write_text('')
    monkeypatch.setattr(capture_keys, 'ROOT', tmp_path)
    monkeypatch.setattr(capture_keys, 'EXAMPLES', ROOT / 'src' / 'spintropy' / 'examples')
    monkeypatch.setattr(capture_keys, 'MATLAB', MATLAB_EXAMPLES)
    monkeypatch.setattr(capture_keys, 'ROSTER', tmp_path / 'roster.txt')
    monkeypatch.setattr(capture_keys, 'TABLE', tmp_path / 'capture_keys.tsv')
    monkeypatch.setattr(capture_keys, 'NONDET', tmp_path / 'nondeterministic_examples.txt')
    monkeypatch.setattr(capture_keys, 'OVERRIDES', tmp_path / 'no_overrides.tsv')

    # The derived rows, by example
    capture_keys.build()
    lines = (tmp_path / 'capture_keys.tsv').read_text().splitlines()
    rows = {row['example']: row for row in (dict(zip(lines[0].split('\t'), line.split('\t'))) for line in lines[1:])}

    # Each refused name is out of keys and in dropped as a cell, and the row keeps its other keys
    for example, refused in REFUSED_IN_THE_SWEEP.items():
        row = rows[example]
        assert refused not in row['keys'].split(','), row
        assert f'{refused}:cell' in row['dropped'].split(','), row
        assert row['status'] == 'OK' and row['keys'] != '-', row


#: The Python side of every oracle case below: it plots grid_sizes and grid['betas'], so it derives `grid.betas`.
PYTHON_GRID_SIZES_AND_BETAS = """\
import matplotlib.pyplot as plt


def example():
    grid_sizes = [1, 2]
    grid = {'betas': [0.1, 0.2]}
    plt.plot(grid_sizes, grid['betas'])
"""

#: A local function that returns a cell from a call no form names, so that only a USE can show the cell.
SIMULATE = 'function [values,sizes]=simulate()\nvalues=num2cell([1 2]);\nsizes=[1 2];\nend'

#: (case, key, body, local functions, what MATLAB's hook did with the key). MATLAB R2025b ran each oracle_source()
#: through the real scripts/matlab_benchmarks/spinach_capture.m: `refused` is the hook's "is not numeric", `accepted`
#: a capture file that holds the key. No case raised before the hook.
MATLAB_ORACLE = [
    # a cell, shown by one form
    ('cell-constructor', 'sig_ints', 'sig_ints=cell(2,1);', '', 'refused'),
    ('cell-constructor-spaced', 'sig_ints', 'sig_ints = cell (2,1);', '', 'refused'),
    ('brace-literal', 'sig_ints', 'sig_ints={[1 2],[3 4]};', '', 'refused'),
    ('brace-assignment', 'sig_ints', 'sig_ints{2}=[3 4];', '', 'refused'),
    (
        'brace-use-of-a-returned-cell',
        'sig_ints',
        '[sig_ints,grid_sizes]=simulate();\nfirst_row=sig_ints{1};',
        SIMULATE,
        'refused',
    ),
    (
        'cell2mat-of-a-returned-cell',
        'sig_ints',
        '[sig_ints,grid_sizes]=simulate();\ntotal=sum(cell2mat(sig_ints));',
        SIMULATE,
        'refused',
    ),
    # a cell, shown only by a use after a string or a transpose on the same line
    (
        'use-after-a-percent-in-a-string',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nlabel='50%'; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    (
        'use-after-dots-in-a-string',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nlabel='wait...'; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    (
        'use-after-a-transpose',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nrows=grid_sizes'; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    (
        'use-after-a-bracket-transpose',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nrows=[1 2]'; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    (
        'use-after-a-double-transpose',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nrows=grid_sizes''; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    (
        'use-after-a-dot-transpose',
        'sig_ints',
        "sig_ints=num2cell([1 2]);\nrows=grid_sizes.'; first_row=sig_ints{1};",
        '',
        'refused',
    ),
    # numeric or logical, beside braces and cells it is not
    ('label', 'sig_ints', "sig_ints=zeros(2,1);\nlabel='sig_ints{1}';", '', 'accepted'),
    ('comment-line', 'sig_ints', 'sig_ints=zeros(2,1);\n% sig_ints{1} would be a cell', '', 'accepted'),
    ('trailing-comment', 'sig_ints', 'sig_ints=zeros(2,1); % sig_ints=cell(2,1);', '', 'accepted'),
    ('string-after-a-space', 'sig_ints', "sig_ints=zeros(2,1);\nlabel=['rows ' 'sig_ints{1}'];", '', 'accepted'),
    ('string-after-a-comma', 'sig_ints', "sig_ints=zeros(2,1);\nlabel=strcat('a','sig_ints{1}');", '', 'accepted'),
    ('string-after-a-brace', 'sig_ints', "sig_ints=zeros(2,1);\nlabels={'sig_ints{1}'};", '', 'accepted'),
    (
        'string-after-a-transpose',
        'sig_ints',
        "sig_ints=zeros(2,1);\nrows=grid_sizes'; label='sig_ints{1}';",
        '',
        'accepted',
    ),
    ('doubled-quote', 'sig_ints', "sig_ints=zeros(2,1);\nlabel='it''s sig_ints{1}';", '', 'accepted'),
    ('double-quoted', 'sig_ints', 'sig_ints=zeros(2,1);\nlabel="sig_ints{1}";', '', 'accepted'),
    (
        'continuation-tail',
        'sig_ints',
        'sig_ints=zeros(2,1);\ntotal=grid_sizes(1)+ ... sig_ints{1}\n      grid_sizes(2);',
        '',
        'accepted',
    ),
    ('longer-names', 'sig_ints', 'sig_ints=zeros(2,1);\nother_sig_ints{1}=2;\nsig_ints_all={};', '', 'accepted'),
    ('field-of-a-struct', 'sig_ints', 'sig_ints=zeros(2,1);\nparameters.sig_ints={1};', '', 'accepted'),
    ('result-of-cell2mat', 'sig_ints', 'parts={[1 2],[3 4]};\nsig_ints=cell2mat(parts);', '', 'accepted'),
    ('element-of-a-cell', 'sig_ints', 'parts={[1 2],[3 4]};\nsig_ints=parts{2};', '', 'accepted'),
    ('transposed-element-of-a-cell', 'sig_ints', "parts={[1 2]};\nsig_ints=parts{1}';", '', 'accepted'),
    ('isequal-with-a-cell', 'sig_ints', 'sig_ints=zeros(2,1);\nmatched=isequal(sig_ints,{0});', '', 'accepted'),
    ('sparse', 'sig_ints', 'sig_ints=sparse([1 0;0 2]);', '', 'accepted'),
    ('logical', 'sig_ints', 'sig_ints=true(2,1);', '', 'accepted'),
    # quotes of the other kind inside a string, and forms spelled with spaces or end
    (
        'use-after-a-double-quoted-apostrophe',
        'sig_ints',
        'sig_ints=num2cell([1 2]);\nlabel="it\'s"; first_row=sig_ints{1};',
        '',
        'refused',
    ),
    (
        'use-after-a-double-quoted-percent',
        'sig_ints',
        'sig_ints=num2cell([1 2]);\nlabel="50%"; first_row=sig_ints{1};',
        '',
        'refused',
    ),
    ('use-with-end', 'sig_ints', 'sig_ints=num2cell([1 2]);\nlast_row=sig_ints{end};', '', 'refused'),
    (
        'cell2mat-with-spaces',
        'sig_ints',
        '[sig_ints,grid_sizes]=simulate();\ntotal=sum(cell2mat( sig_ints ));',
        SIMULATE,
        'refused',
    ),
    (
        'label-after-a-double-quoted-apostrophe',
        'sig_ints',
        "sig_ints=zeros(2,1);\nlabel=\"it's\"; note='sig_ints{1}';",
        '',
        'accepted',
    ),
    (
        'field-of-an-element-of-a-struct-array',
        'sig_ints',
        'sig_ints=zeros(2,1);\nrecords(1).sig_ints={1};',
        '',
        'accepted',
    ),
    (
        'used-field-of-an-element-of-a-struct-array',
        'sig_ints',
        'sig_ints=zeros(2,1);\nrecords(1).sig_ints={1};\nfirst=records(1).sig_ints{1};',
        '',
        'accepted',
    ),
    # a field path, held in a cell or not
    ('field-cell-by-use', 'grid.betas', 'grid.betas=num2cell([0.1 0.2]);\nfirst_beta=grid.betas{1};', '', 'refused'),
    (
        'field-cell2mat-of-a-returned-cell',
        'grid.betas',
        '[grid.betas,grid_sizes]=simulate();\ntotal=sum(cell2mat(grid.betas));',
        SIMULATE,
        'refused',
    ),
    ('field-cell-literal', 'grid.betas', 'grid.betas={0.1,0.2};', '', 'refused'),
    (
        'field-numeric-beside-a-cell-field',
        'grid.betas',
        "grid.betas=[0.1 0.2];\ngrid.labels={'a','b'};",
        '',
        'accepted',
    ),
    (
        'field-numeric-beside-a-used-cell-field',
        'grid.betas',
        "grid.betas=[0.1 0.2];\ngrid.labels={'a','b'};\nfirst_label=grid.labels{1};",
        '',
        'accepted',
    ),
]

#: sha256 of the case texts MATLAB ran, over [[case, .m text], ...] as JSON, as the script that wrote them out for
#: MATLAB printed it.
ORACLE_DIGEST = '068970388ecbf3be042f5e00ebb5fb89ba30922c799d04b4c7b74d8203437535'


def oracle_source(key: str, body: str, local_functions: str) -> str:
    """One oracle case's .m: grid_sizes numeric, the body, the real hook handed the key, then any local functions."""
    # The hook's name for a field path joins it with underscores, as the instrumented copies do
    text = f"function example()\ngrid_sizes=[1 2];\n{body}\nspinach_capture('{key.replace('.', '_')}',{key});\nend\n"
    if local_functions:
        text += f'\n{local_functions}\n'
    return text


def test_the_oracle_cases_are_the_texts_matlab_ran() -> None:
    """The verdicts belong to these texts only: an edited case must be run through MATLAB again."""
    texts = [[case, oracle_source(key, body, local)] for case, key, body, local, _ in MATLAB_ORACLE]
    assert hashlib.sha256(json.dumps(texts).encode()).hexdigest() == ORACLE_DIGEST


@pytest.mark.parametrize(
    ('key', 'body', 'local_functions', 'verdict'),
    [pytest.param(key, body, local, verdict, id=case) for case, key, body, local, verdict in MATLAB_ORACLE],
)
def test_build_keys_exactly_what_matlabs_hook_accepts(
    demo_tree: Path, key: str, body: str, local_functions: str, verdict: str
) -> None:
    """A key MATLAB refused is out of keys and in dropped; a key MATLAB captured is kept, and nothing is dropped."""
    python_source = PYTHON_TWO_KEYS if key == 'sig_ints' else PYTHON_GRID_SIZES_AND_BETAS
    row = build_row_from_m(demo_tree, python_source, oracle_source(key, body, local_functions))

    # Refused: the MATLAB side must never be handed the key, whatever dropped calls it
    if verdict == 'refused':
        assert (row['status'], row['keys'], row['basis']) == ('OK', 'grid_sizes', 'plot')
        assert row['dropped'] in (f'{key}:cell', key)

    # Captured: the key stays, beside grid_sizes, and nothing is dropped
    else:
        assert (row['status'], row['keys'], row['basis'], row['dropped']) == (
            'OK',
            f'grid_sizes,{key}',
            'plot,plot',
            '-',
        )


#: The one refused case left out of the test below, whose cell only an indexed assignment makes, `sig_ints{2}=[3 4]`:
#: matlab_assigns() reads no assignment there, so build() drops the key bare, as a name the .m does not assign, before
#: it asks about cells. The test above still holds it out of keys.
UNSEEN_ASSIGNMENT = 'brace-assignment'


@pytest.mark.parametrize(
    ('key', 'body', 'local_functions'),
    [
        pytest.param(key, body, local, id=case)
        for case, key, body, local, verdict in MATLAB_ORACLE
        if verdict == 'refused' and case != UNSEEN_ASSIGNMENT
    ],
)
def test_a_key_matlabs_hook_refuses_is_dropped_marked_as_a_cell(
    demo_tree: Path, key: str, body: str, local_functions: str
) -> None:
    """dropped says why: `name:cell`, so that no override names the cell whole again."""
    python_source = PYTHON_TWO_KEYS if key == 'sig_ints' else PYTHON_GRID_SIZES_AND_BETAS
    row = build_row_from_m(demo_tree, python_source, oracle_source(key, body, local_functions))
    assert row['dropped'] == f'{key}:cell'


#: The MATLAB captures of the current generation, one .mat per example, and the instrumented copies that wrote them.
MATLAB_CAPTURES = ROOT / 'Validation' / 'matlab-data'
MATLAB_COPIES = ROOT / 'Validation' / 'matlab-examples'


def capture_call_pairs(copy_text: str) -> list[tuple[str, str]]:
    """The ('name', expression) pairs of a copy's spinach_capture call, its continuations joined."""
    # The call starts a line; its argument text runs to the parenthesis that closes it
    call = re.search(r'^\s*spinach_capture\(', copy_text, re.MULTILINE)
    assert call is not None, 'no spinach_capture call'
    depth, position, argument_text = 1, call.end(), []
    while depth:
        character = copy_text[position]
        depth += (character in '([{') - (character in ')]}')
        argument_text.append(character)
        position += 1
    text = re.sub(r'\.\.\.[^\n]*\n', ' ', ''.join(argument_text[:-1]))

    # Arguments split on the commas outside any bracket, then paired as name and expression
    arguments, depth, current = [], 0, ''
    for character in text:
        depth += (character in '([{') - (character in ')]}')
        if character == ',' and depth == 0:
            arguments.append(current.strip())
            current = ''
        else:
            current += character
    arguments.append(current.strip())
    return [(arguments[k].strip("'"), arguments[k + 1]) for k in range(0, len(arguments) - 1, 2)]


def test_no_value_matlab_captured_is_read_as_a_cell() -> None:
    """matlab_cells() never names a value MATLAB's hook accepted: each capture that its copy wrote is the proof.

    The hook writes a value only if it is numeric or logical, so every name a
    capture holds was not a cell when MATLAB captured it. A capture counts only
    when the source_sha256 of its provenance block is the sha256 of its
    instrumented copy, so the call read from the copy is the call that wrote it.
    An expression with a brace names an element and is not looked up.
    """
    h5py = pytest.importorskip('h5py')
    captures = sorted(MATLAB_CAPTURES.glob('*.mat'))
    if not captures:
        pytest.skip(f'no MATLAB capture under {MATLAB_CAPTURES}')

    # Every captured name of every capture whose copy is the one that wrote it; a capture the hook is still
    # rewriting, during a sweep, cannot be opened and is passed over
    checked, offenders = 0, []
    for capture in captures:
        relative = capture.stem.replace('__', '/')
        instrumented, pristine = MATLAB_COPIES / f'{relative}.m', MATLAB_EXAMPLES / f'{relative}.m'
        if not instrumented.is_file() or not pristine.is_file():
            continue
        copy_bytes = instrumented.read_bytes()
        try:
            with h5py.File(capture, 'r') as handle:
                held = set(handle.keys())
                if 'spintropy_provenance' not in held:
                    continue
                block = ''.join(chr(int(code)) for code in handle['spintropy_provenance'][()].flatten())
        except OSError:
            continue
        if f'source_sha256={hashlib.sha256(copy_bytes).hexdigest()}' not in block:
            continue
        cells = capture_keys.matlab_cells(pristine)
        for name, expression in capture_call_pairs(copy_bytes.decode(errors='replace')):
            if name in held and '{' not in expression:
                checked += 1
                if expression in cells:
                    offenders.append(f'{relative}: {expression}, captured as {name}')

    # A run that matched no capture to its copy proves nothing, and says so
    if not checked:
        pytest.skip(f'no capture under {MATLAB_CAPTURES} was written by its present copy')
    assert not offenders, f'{len(offenders)} of {checked} captured values read as cells:\n' + '\n'.join(offenders)
