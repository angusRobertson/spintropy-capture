"""`instrument_examples.py`: `verify`'s verdicts and which of them gate, and what `apply` writes where.

WHY THIS TEST EXISTS. `Validation/matlab-examples/` holds the generated copies
of upstream `.m` files, and nothing on disk records which generation of
upstream any of them came from. A copy that has gone stale is still valid
MATLAB, still carries its capture call, still runs, and still books a verdict
in the parity table -- against code the port stopped being compared to. The
check that catches that has to be trusted on sight, because acting on it means
re-running the corpus.

So the cases below are about the CONTRACT rather than the arithmetic:

  * a copy just written by `apply` reads current, or the check is worthless;
  * a moved pristine `.m`, a changed key list and a hand-edit each read
    DRIFTED, and each says which;
  * a copy whose pristine `.m` is gone reads orphaned;
  * a copy that will not open costs ITSELF a verdict and not the run: a
    directory named `x.m` under the generated tree, which `rglob` returns and
    which raises `IsADirectoryError` when read, must not leave every healthy
    copy unreported. It reads unreadable, and unreadable GATES: these are
    tracked source rather than the routinely-corrupt captures the sibling gate
    reads, so an empty bucket is the normal state and a copy nobody can read is
    one this check's claim has not been established for;
  * a copy the manifest cannot speak for reads unmanifested, and that GATES
    too: otherwise striking one row from a text file would be enough to take a
    copy out of the comparison at exit 0, one file at a time;
  * `verify` returns 0 only when every copy is current and 1 otherwise, and
    `main()` passes that on as the exit code, measured for a clean copy and a
    drifted one so the CLI wiring is covered too.

AND THE REASON IS HELD TO THE SAME STANDARD AS THE VERDICT, because a report
acted on by re-running the corpus is only as good as the account it gives:

  * EVERY cause is reported, never the first one found. Two things can be wrong
    with one copy -- an uninstrumentable insertion point AND a hand-edited
    block, a manifest status AND a pristine `.m` that moved -- and the repairs
    are unrelated, so a reader shown one of them fixes half of what is wrong and
    the check goes green on a copy that is still stale.
  * A SINGLE LINE MEANS A SINGLE CAUSE. Several are counted and numbered, which
    is what makes the difference visible without reading the script.
  * THE MULTI-CAUSE COPIES BELOW ARE SYNTHETIC. Every drifted copy measured on
    the real tree had one cause, so these cases are built here rather than
    borrowed from disk, and that is the point of building them: the path is real
    and unexercised, so a test is the only thing holding it.
  * NOTHING IS CLAIMED ABOUT UPSTREAM THAT WAS NOT MEASURED. The relation
    between a copy's generation and the recorded baseline is asked of
    `git merge-base --is-ancestor`, both ways, and each of the six states it can
    land in is spelled differently -- including "no baseline is recorded", which
    a `startswith` test on the SHA would report as OLDER, and including
    DESCENDANT, which is the state that reading OLDER gets backwards.

THE KEY GRAMMAR, THE MATLAB INSERTION POINT AND THE CAPTURE POINT. Three rules,
labelled R1 to R3 in this file, and the real-file cases, labelled R12.
Synthetic cases hold the rules on a miniature tree:

  * R1: a key is a name followed by any number of 1-based cell indices `{k}`
    and fields `.field`; `levels{2}` is captured as `levels_2`, `levels[1]` in
    Python, and `answers{2}.obs` as `answers_2_obs`, `answers[1]['obs']`. A key
    outside the grammar (`levels{0}`, `levels{x}`), or two keys that generate
    one name (`a{1}` beside `a_1`), FAILS its row and nothing is written;
  * R2: in a `.m` with a local function, the MATLAB call goes before the
    closing `end` of the FIRST column-0 function, and the keys are checked
    against the Python `def` named after the file. Before the file's last
    `end` the call would sit inside the local function, where the declared
    keys need not be bound;
  * R3: a row of `Validation/corpus/capture_points.tsv` moves the call into a
    named helper on both sides, and without its row that example is BLOCKED.

Real-file cases hold the same rules on the tracked tree, so that the grammar is
exercised on a real example: mn3_trimer_levels keeps its four keys, renders
`'levels_2',levels{2}`, and a Python call written into a sandbox copy binds
`levels_n` to `levels[n-1]`; top_q_nutation_ensemble_b1_r captures nu, offsets
and dnp inside top_field_profile_b1_r, its capture point; fumarate_global
captures in fumarate_global; and `verify` reads those three copies current.

THE REFUSALS OF R2 AND R3, AND WHAT `apply` AND `verify` MAKE OF THEM. Each
refusal has a case of its own, so that deleting it or narrowing its condition
turns a test red:

  * a missing or malformed `capture_points.tsv` stops the run, naming the file
    and the line, before anything is written or judged;
  * a `.m` with no column-0 function, a capture point naming a function the
    `.m` declares no times or twice, and a function with no line that is `end`
    alone each raise InsertionPointError: `apply` books the row FAIL and writes
    neither side, and `verify` books an existing copy DRIFTED and says why;
  * a declared key outside the grammar has `verify` book the copy unmanifested;
  * a Python function that ends in a `return` or a `raise` is refused, because
    the call would follow it and never run, and neither side is written; an
    earlier `return` is not refused.

EVERYTHING ELSE RUNS AGAINST A TREE BUILT UNDER `tmp/`, never against the real
`Validation/matlab-examples/`, and the real-file cases only read the tree: what
they write -- a Python call into a copy of the example, and three copies for
`verify` to judge -- goes to a sandbox under `tmp/`. pytest's own
`tmp_path` is not used: it lands under `/tmp`, the root disk of whatever machine
runs the test, which other users share and which can fill. git is
FAKED throughout for the same reason it is faked in the fixture: a scratch
repository would test git, and the real one is a checkout other work shares.

WHICH SCRIPT AND WHICH TREE. Those of the repository named by the environment
variable B4_TEST_ROOT, by default this one. A mutation run points it at a
private tree whose script or capture-point table carries the mutant. Run this
file in a pytest process of its own when B4_TEST_ROOT is set: the script is
imported by name, and the module-level check below refuses to collect if a
module of that name was already imported from another root.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from _paths import ROOT

#: The repository whose scripts/ and tracked tree are under test: this one, or a private tree.
TEST_ROOT = Path(os.path.abspath(os.environ.get('B4_TEST_ROOT', str(ROOT))))

if not (TEST_ROOT / 'scripts' / 'instrument_examples.py').is_file():
    raise RuntimeError(f'B4_TEST_ROOT={TEST_ROOT} holds no scripts/instrument_examples.py to test')

sys.path.insert(0, str(TEST_ROOT / 'scripts'))
sys.path.insert(0, str(TEST_ROOT / 'scripts' / 'lib'))

import corpus  # noqa: E402
import instrument_examples as ie  # noqa: E402

# A module of this name imported earlier in the same session from another root
# would be served from the cache, and a mutation run would then test the
# unmutated script and record a survivor that never ran.
if Path(ie.__file__).parent != TEST_ROOT / 'scripts':
    raise RuntimeError(
        f'instrument_examples was imported from {ie.__file__}, not from {TEST_ROOT / "scripts"}: '
        'run this file in a pytest process of its own when B4_TEST_ROOT is set'
    )

PRISTINE = """% A demonstration example.
%
% somebody@example.org

function {name}()

spectrum=1; fid=2;
disp(spectrum);

end
"""

PYTHON = """from spintropy import spinach_capture


def {name}():
    spectrum = 1
    fid = 2
    spinach_capture(spectrum=spectrum, fid=fid)
"""

# Two top-level functions, the helper LAST. `example_function()` inserts at the `def` named after the
# file, so the trailing helper, where none of the declared keys exist, is inert.
PYTHON_WITH_TRAILING_HELPER = (
    PYTHON
    + """

def _helper():
    return 0
"""
)

# The same example before `apply` has ever touched it: no capture call, and no import to add it to.
# `PYTHON` above is the AFTER state, right for `verify` and wrong for exercising the Python writer. It
# ends in a statement a call can follow, since a function ending in a `return` is refused.
PYTHON_UNINSTRUMENTED = """def {name}():
    spectrum = 1
    fid = 2
    print(spectrum + fid)
"""

# A declared key that exists in NO enclosing scope: `fid` is a local of the nested `_inner`, as a spectrum
# computed inside an optimiser's cost function is. This is the condition `keys_in_scope` is for, and no
# choice of where the call goes can bring a nested local into scope.
PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE = """from spintropy import spinach_capture


def {name}():
    def _inner():
        spectrum = 1
        fid = 2
        return spectrum + fid

    return _inner()
"""


class Bench:
    """A miniature of the real layout: pristine tree, copies, roster, manifest, capture points."""

    def __init__(self, work: Path) -> None:
        self.work = work
        self.rows: list[tuple[str, str, str]] = []
        self.points: list[tuple[str, str, str, str]] = []
        self.bindings: list[tuple[str, str, str, str]] = []

    def add(
        self,
        name: str,
        keys: str = 'spectrum,fid',
        status: str = 'OK',
        python: str = PYTHON,
        pristine: str = PRISTINE,
    ) -> str:
        """Register one example and write its pristine `.m` and its `.py`."""
        stem = f'demo/{name}'
        self._write(self.work / 'Spinach-main-live' / 'examples' / f'{stem}.m', pristine.format(name=name))
        self._write(self.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py', python.format(name=name))
        self.rows.append((f'{stem}.py', status, keys))
        return stem

    def capture_point(self, stem: str, python_function: str, matlab_function: str, why: str) -> None:
        """Register a row of the capture-point table, written by `finish`."""
        self.points.append((f'{stem}.py', python_function, matlab_function, why))

    def binding(self, stem: str, name: str, expression: str, why: str = 'the .m gives the result no name') -> None:
        """Register a row of the binding table, written by `finish`."""
        self.bindings.append((f'{stem}.py', name, expression, why))

    def generate(self, stem: str, keys: list[str] | None = None) -> Path:
        """Write the copy exactly as `apply` would -- through the real renderer."""
        source = (self.work / 'Spinach-main-live' / 'examples' / f'{stem}.m').read_text()
        dst = self.work / 'Validation' / 'matlab-examples' / f'{stem}.m'
        self._write(dst, ie.render_matlab(source, keys or ['spectrum', 'fid']))
        return dst

    def repoint_pristine(self, stem: str, text: str) -> None:
        self._write(self.work / 'Spinach-main-live' / 'examples' / f'{stem}.m', text)

    def record_baseline(self, text: str) -> None:
        """Write `Validation/upstream_baseline.txt`. Absent unless a test asks for it."""
        self._write(self.work / 'Validation' / 'upstream_baseline.txt', text)

    def drop_pristine(self, stem: str) -> None:
        (self.work / 'Spinach-main-live' / 'examples' / f'{stem}.m').unlink()

    def make_unreadable(self, stem: str, side: str) -> Path:
        """Turn one `.m` into something that will not open, on either side.

        A DIRECTORY, not `chmod 000`. Mode 000 is readable by root, so a test
        resting on it passes for one user and reports the wrong thing for
        another; a directory fails the read for everybody. `rglob('*.m')`
        returns it, `read_text(errors='replace')` raises `IsADirectoryError` on
        it, and it leaves `Path.exists()` True, so the orphan check ahead of it still
        passes and the unreadable branch is the one under test.
        """
        roots = {
            'copy': self.work / 'Validation' / 'matlab-examples',
            'pristine': self.work / 'Spinach-main-live' / 'examples',
        }
        path = roots[side] / f'{stem}.m'
        path.unlink()
        path.mkdir()
        return path

    def finish(self) -> None:
        """Write the roster, the manifest and the capture-point table, which are read once per `verify`."""
        roster = '\n'.join(f'{py}\t{py}' for py, _, _ in self.rows) + '\n'
        self._write(self.work / 'Validation' / 'corpus' / 'roster.txt', roster)
        head = 'example\tstatus\tkeys\tbasis\tdropped\n'
        body = ''.join(f'{py}\t{status}\t{keys}\tplot\t-\n' for py, status, keys in self.rows)
        self._write(self.work / 'Validation' / 'corpus' / 'capture_keys.tsv', head + body)
        points = ''.join('\t'.join(point) + '\n' for point in self.points)
        self._write(self.work / 'Validation' / 'corpus' / 'capture_points.tsv', CAPTURE_POINTS_HEAD + points)
        bindings = ''.join('\t'.join(binding) + '\n' for binding in self.bindings)
        self._write(self.work / 'Validation' / 'corpus' / 'capture_bindings.tsv', CAPTURE_BINDINGS_HEAD + bindings)

    @staticmethod
    def _write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


#: The capture-point table's header line, which `capture_points()` checks before reading any row.
CAPTURE_POINTS_HEAD = 'example\tpython_function\tmatlab_function\twhy\n'

#: The binding table's header line, which `capture_bindings()` checks before reading any row.
CAPTURE_BINDINGS_HEAD = 'example\tname\tmatlab_expression\twhy\n'


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch):
    """A throwaway tree under `tmp/`, with every module path pointed at it."""
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=scratch, prefix='verify-'))

    monkeypatch.setattr(ie, 'ROOT', work)
    monkeypatch.setattr(ie, 'LIVE', work / 'Spinach-main-live')
    monkeypatch.setattr(ie, 'REFERENCE', work / 'Spinach-main-live' / 'examples')
    monkeypatch.setattr(ie, 'GENERATED', work / 'Validation' / 'matlab-examples')
    monkeypatch.setattr(ie, 'EXAMPLES', work / 'src' / 'spintropy' / 'examples')
    monkeypatch.setattr(ie, 'KEYS', work / 'Validation' / 'corpus' / 'capture_keys.tsv')
    monkeypatch.setattr(ie, 'BASELINE', work / 'Validation' / 'upstream_baseline.txt')
    monkeypatch.setattr(corpus, 'ROSTER', work / 'Validation' / 'corpus' / 'roster.txt')
    # The bench's own capture-point table, header only until a test adds a row,
    # so that the real table's rows never reach a miniature example.
    capture_points = work / 'Validation' / 'corpus' / 'capture_points.tsv'
    capture_points.parent.mkdir(parents=True, exist_ok=True)
    capture_points.write_text(CAPTURE_POINTS_HEAD)
    monkeypatch.setattr(ie, 'CAPTURE_POINTS', capture_points)
    # And its own binding table, header only until a test adds a row
    capture_bindings = work / 'Validation' / 'corpus' / 'capture_bindings.tsv'
    capture_bindings.write_text(CAPTURE_BINDINGS_HEAD)
    monkeypatch.setattr(ie, 'CAPTURE_BINDINGS', capture_bindings)
    # No git in a scratch tree. Deterministic rather than inheriting whatever
    # repository happens to enclose tmp/.
    monkeypatch.setattr(ie, '_git', lambda *args: None)

    try:
        yield Bench(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# A full 40-character SHA on each side, because the check being tested is that ANCESTRY IS ASKED OF GIT
# rather than read off the text of the SHA. The two share no prefix, so a `startswith` comparison between
# them is false whatever the real relation is.
BASE_SHA = '818654cfaff1e503abd798eaa243f34d2a15e152'
GEN_SHA = 'a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4'

# The exit codes `git merge-base --is-ancestor` uses, and the third one that
# is neither: 128 is what it returns for a revision the repository does not have.
YES, NO, BROKEN = 0, 1, 128

ANCESTOR = {(GEN_SHA, BASE_SHA): YES, (BASE_SHA, GEN_SHA): NO}
DESCENDANT = {(GEN_SHA, BASE_SHA): NO, (BASE_SHA, GEN_SHA): YES}
SAME_COMMIT = {(GEN_SHA, BASE_SHA): YES, (BASE_SHA, GEN_SHA): YES}
DIVERGED = {(GEN_SHA, BASE_SHA): NO, (BASE_SHA, GEN_SHA): NO}
UNANSWERABLE = {(GEN_SHA, BASE_SHA): BROKEN, (BASE_SHA, GEN_SHA): BROKEN}


class Proc:
    """What `subprocess.run` hands back, in the two fields `_git` reads."""

    def __init__(self, out: bytes = b'', code: int = 0) -> None:
        self.stdout = out
        self.returncode = code


def fake_git(generation: str, ancestry: dict[tuple[str, str], int], calls: list | None = None):
    """A `_git` that answers from a script rather than from a repository.

    `generation` is the upstream text `git show` produces -- the text the copy
    under test was built from -- and `ancestry` is the answer to each
    `merge-base --is-ancestor` question, keyed by the pair it is asked about.

    A question the dict does not carry raises `KeyError`, which is deliberate:
    the tests where no baseline is recorded pass an EMPTY dict, so consulting
    git at all fails the test rather than quietly returning a default.
    """

    def run(*args: str):
        if calls is not None:
            calls.append(args)
        if args[0] == 'log':
            return Proc(f'{GEN_SHA} 2026-04-26 an upstream edit\n'.encode())
        if args[0] == 'show':
            return Proc(generation.encode())
        if args[0] == 'merge-base':
            assert args[1] == '--is-ancestor', args
            return Proc(code=ancestry[(args[2], args[3])])
        raise AssertionError(f'unexpected git subcommand: {args!r}')

    return run


def source_drift_report(bench, monkeypatch, capsys, ancestry, baseline=BASE_SHA, calls=None) -> str:
    """One copy, drifted against upstream, reported with `ancestry` for an answer.

    The copy is generated from the pristine text and the pristine is then moved
    underneath it, which is the shape of a source-side drift on disk. `git show`
    is scripted to return the text the copy was built
    from, so the generation resolves and the baseline relation is reached.
    """
    stem = bench.add('one')
    bench.generate(stem)
    generation = PRISTINE.format(name='one')
    bench.repoint_pristine(stem, generation.replace('disp(spectrum);', 'disp(fid);'))
    if baseline is not None:
        bench.record_baseline(baseline)
    bench.finish()

    monkeypatch.setattr(ie, '_git', fake_git(generation, ancestry, calls))
    assert ie.verify() == 1
    return capsys.readouterr().out


def test_a_copy_apply_just_wrote_is_current(bench, capsys) -> None:
    bench.generate(bench.add('one'))
    bench.finish()
    assert ie.verify() == 0
    out = capsys.readouterr().out
    assert '1  current' in out
    # The summary always names every verdict; nothing may be LISTED under one.
    assert '0  DRIFTED' in out
    assert 'DRIFTED       ' not in out


def test_a_changed_pristine_reads_drifted_and_says_so(bench, capsys) -> None:
    stem = bench.add('one')
    bench.generate(stem)
    bench.repoint_pristine(stem, PRISTINE.format(name='one').replace('disp(spectrum);', 'disp(fid);'))
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'DRIFTED       demo/one.m' in out
    # No history to consult here, so it must SAY it cannot separate the cause
    # rather than assert one.
    assert 'NOT SEPARATED' in out
    assert '1  DRIFTED' in out


def test_a_changed_key_list_reads_drifted_and_says_so(bench, capsys) -> None:
    stem = bench.add('one')
    bench.generate(stem, keys=['spectrum'])
    # The manifest declares spectrum,fid -- the copy carries only spectrum
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'the manifest key list changed' in out
    assert 'NOT SEPARATED' not in out


def test_a_hand_edited_copy_reads_drifted(bench, capsys) -> None:
    stem = bench.add('one')
    copy = bench.generate(stem)
    copy.write_text(copy.read_text().replace(ie.BLOCK_HEADER[0], '% somebody rewrote this by hand'))
    bench.finish()

    assert ie.verify() == 1
    assert 'no capture block in the shape this script writes' in capsys.readouterr().out


def test_a_copy_whose_pristine_is_gone_reads_orphaned(bench, capsys) -> None:
    stem = bench.add('one')
    bench.generate(stem)
    bench.drop_pristine(stem)
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'orphaned      demo/one.m' in out
    assert '1  orphaned' in out
    assert '0  DRIFTED' in out


def test_an_unmanifested_copy_gates_because_nothing_can_validate_it(bench, capsys) -> None:
    """An unmanifested copy gates, because nothing has established that it is in order.

    The copy may be in perfect order, but that is exactly what has not been
    established -- and if it did not gate, striking one row from a text file
    would be enough to take a copy out of the comparison at exit 0, one file at
    a time. See the companion below, which is the same copy with its bytes
    replaced.
    """
    stem = bench.add('one')
    bench.generate(stem)
    # Written to disk, then struck from the roster
    orphan_row = bench.rows.pop()
    bench.add('two')
    bench.generate('demo/two')
    bench.finish()
    assert orphan_row[0] == 'demo/one.py'

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'unmanifested  demo/one.m' in out
    assert 'no roster row names this path' in out
    assert '1  unmanifested' in out


def test_an_unmanifested_copy_may_be_arbitrarily_wrong(bench, capsys) -> None:
    """Why the verdict above gates: nothing compared these bytes to anything."""
    stem = bench.add('one')
    bench.generate(stem)
    (ie.GENERATED / 'demo' / 'one.m').write_text('% ARBITRARILY WRONG\ndelete_all_the_things();\n')
    bench.rows.pop()
    bench.add('two')
    bench.generate('demo/two')
    bench.finish()

    assert ie.verify() == 1
    assert '1  unmanifested' in capsys.readouterr().out


def test_an_empty_tree_gates_rather_than_reading_as_perfect(bench, capsys) -> None:
    """A wiped or mis-pointed GENERATED is otherwise a clean bill of health."""
    bench.add('one')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'NOTHING WAS CHECKED' in out
    assert '0  copies' in out


def test_an_unreadable_copy_costs_ITSELF_a_verdict_and_not_the_whole_run(bench, capsys) -> None:
    """One bad entry must not take the gate down before it prints.

    A directory named `x.m` under the generated tree is returned by
    `GENERATED.rglob('*.m')`, and `read_text` raises `IsADirectoryError` on it.
    Unguarded, `verify` would print nothing and return no exit code, so every
    healthy copy would go unreported because of one entry that is not even a
    file. The healthy one must still be judged.
    """
    bench.generate(bench.add('one'))
    bench.generate(bench.add('two'))
    bench.make_unreadable('demo/two', 'copy')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'unreadable    demo/two.m' in out
    assert 'IsADirectoryError' in out
    assert 'the copy under matlab-examples/ would not open' in out
    # The point of the guard: the OTHER copy still gets its verdict.
    assert '1  current' in out
    assert '1  unreadable' in out
    assert '0  DRIFTED' in out


def test_an_unreadable_pristine_is_named_on_ITS_side(bench, capsys) -> None:
    """The pristine read is guarded too, and the reason must say which side.

    A directory leaves `Path.exists()` True, so this is not the orphan case: the
    file the copy is checked against is there and will not open, and the repairs
    differ -- one is a `Spinach-main-live/` checkout to fix, the other a copy to
    regenerate.
    """
    stem = bench.add('one')
    bench.generate(stem)
    bench.make_unreadable(stem, 'pristine')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'unreadable    demo/one.m' in out
    assert 'the pristine .m under Spinach-main-live/examples/ would not open' in out
    assert 'matlab-examples/ would not open' not in out
    assert '0  orphaned' in out


def test_both_sides_unreadable_are_BOTH_reported(bench, capsys) -> None:
    """Same contract as the drift causes: every cause, numbered when there is more than one."""
    stem = bench.add('one')
    bench.generate(stem)
    bench.make_unreadable(stem, 'copy')
    bench.make_unreadable(stem, 'pristine')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert '2 causes, ALL of them:' in out
    assert '(1) the copy under matlab-examples/ would not open' in out
    assert '(2) the pristine .m under Spinach-main-live/examples/ would not open' in out


def test_an_unreadable_copy_GATES_even_without_a_roster_row(bench, capsys) -> None:
    """Why the read is asked SECOND, ahead of the manifest questions.

    `unmanifested` gates as well, so the order does not decide the exit code;
    it decides what the report names. Asking the manifest first would
    book a copy that is BOTH unreadable and unrostered as unmanifested, which
    names the manifest -- and the bytes are what every later question is asked
    about, so a file that will not open is the fact to report.
    """
    stem = bench.add('one')
    bench.generate(stem)
    bench.make_unreadable(stem, 'copy')
    # Written to disk, then struck from the roster
    bench.rows.pop()
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'unreadable    demo/one.m' in out
    assert '1  unreadable' in out
    assert '0  unmanifested' in out


def test_read_guarded_names_the_io_failures_and_passes_undecodable_bytes(bench) -> None:
    """The catch is `OSError` and that is the WHOLE set, which is why it is bounded.

    `compare_corpus.py` catches `Exception` because it opens arbitrarily damaged
    binary captures. This opens text with `errors='replace'`, which cannot raise
    on content, so the only failure left is I/O. The three modes below are
    root-independent; `chmod 000` gives `PermissionError`, but it is not
    asserted here because it does not fail for root and a test that passes for
    one user only is worse than none.
    """
    work = bench.work

    good = work / 'good.m'
    good.write_bytes(b'function x()\n\xff\xfe\x00 end\n')
    text, why = ie.read_guarded(good)
    assert why is None, 'undecodable bytes are what errors="replace" is for -- not an I/O failure'
    assert text is not None and 'function x()' in text

    (work / 'adir.m').mkdir()
    loop = work / 'loop.m'
    loop.symlink_to(loop)
    dangling = work / 'dangling.m'
    dangling.symlink_to(work / 'nothing.m')

    for path, expected in ((work / 'adir.m', 'IsADirectoryError'), (loop, 'OSError'), (dangling, 'FileNotFoundError')):
        text, why = ie.read_guarded(path)
        assert text is None, path
        assert why is not None and why.startswith(expected), (path, why)
        # One line, because it is printed under a verdict and may be numbered.
        assert '\n' not in why


def test_a_trailing_helper_no_longer_moves_the_insertion_point(bench, capsys) -> None:
    """A trailing top-level `def` does not take the insertion point with it.

    The call goes into the `def` named after the file, where the declared keys
    are in scope, so `_helper`, last in the file, is inert and the copy reads
    current.
    """
    stem = bench.add('one', python=PYTHON_WITH_TRAILING_HELPER)
    bench.generate(stem)
    bench.finish()

    assert ie.verify() == 0
    assert '1  current' in capsys.readouterr().out


def test_a_key_that_exists_only_in_a_nested_scope_still_blocks_the_copy(bench, capsys) -> None:
    """What no insertion rule can repair, and the report names the function.

    Moving the call to the example's own function brings nothing new into scope
    from a nested one, so this verdict stands whatever the rule -- and it must, since
    `spinach_capture(fid=fid)` would raise `NameError` at the call site and take
    the example down even with capture switched off.
    """
    stem = bench.add('one', python=PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE)
    bench.generate(stem)
    bench.finish()

    assert ie.verify() == 1
    assert 'no declared key is in scope in one(), where `apply` inserts' in capsys.readouterr().out


def test_an_uninstrumentable_copy_still_reports_source_drift(bench, capsys) -> None:
    """Two things wrong, both said.

    The key-scope verdict short-circuits before the byte comparison, because
    with no key list there is nothing to render. The SOURCE side needs no keys,
    so it is still checked -- a reader who repairs only the verdict they were
    shown would otherwise repair half of what is wrong.
    """
    stem = bench.add('one', python=PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE)
    bench.generate(stem)
    bench.repoint_pristine(stem, '% moved\n\nfunction one()\n\nspectrum=1; fid=2;\n\nend\n')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert '2 causes, ALL of them:' in out
    assert '(1) no declared key is in scope in one()' in out
    assert '(2) the pristine text changed' in out


def test_a_non_OK_manifest_row_reads_drifted(bench, capsys) -> None:
    stem = bench.add('one', status='RANDOM')
    bench.generate(stem)
    bench.finish()

    assert ie.verify() == 1
    assert 'the manifest now says status RANDOM' in capsys.readouterr().out


def test_the_list_is_bounded_and_all_lifts_the_bound(bench, capsys) -> None:
    for n in range(ie.LIST_CAP + 3):
        stem = bench.add(f'e{n:02d}')
        bench.generate(stem)
        bench.repoint_pristine(stem, f'% changed {n}\n\nfunction e{n:02d}()\n\nspectrum=1; fid=2;\n\nend\n')
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert out.count('DRIFTED       demo/') == ie.LIST_CAP
    assert 'and 3 more DRIFTED' in out

    assert ie.verify(show_all=True) == 1
    out = capsys.readouterr().out
    assert out.count('DRIFTED       demo/') == ie.LIST_CAP + 3
    assert 'more DRIFTED' not in out


def test_main_exits_1_on_drift_and_0_when_clean(bench, monkeypatch, capsys) -> None:
    stem = bench.add('one')
    bench.generate(stem)
    bench.finish()

    monkeypatch.setattr(sys, 'argv', ['instrument_examples.py', 'verify'])
    with pytest.raises(SystemExit) as clean:
        ie.main()
    assert clean.value.code == 0

    bench.repoint_pristine(stem, '% gone sideways\n\nfunction one()\n\nspectrum=1; fid=2;\n\nend\n')
    with pytest.raises(SystemExit) as dirty:
        ie.main()
    assert dirty.value.code == 1
    assert 'DRIFTED' in capsys.readouterr().out


def test_verify_writes_nothing(bench) -> None:
    stem = bench.add('one')
    copy = bench.generate(stem)
    bench.repoint_pristine(stem, '% moved\n\nfunction one()\n\nspectrum=1; fid=2;\n\nend\n')
    bench.finish()
    before = {p: p.read_bytes() for p in sorted(bench.work.rglob('*')) if p.is_file()}

    assert ie.verify() == 1

    after = {p: p.read_bytes() for p in sorted(bench.work.rglob('*')) if p.is_file()}
    assert after == before, 'verify must be read-only -- it reports, it does not repair'
    assert copy.exists()


def test_the_writer_writes_exactly_what_the_renderer_renders(bench) -> None:
    """One definition of the rendering, which is what makes `verify` exact.

    A second spelling of the insertion rule would make every finding a question
    about which of the two implementations is right, so this fails the moment
    `instrument_matlab` stops going through `render_matlab`.
    """
    bench.add('one')
    bench.finish()
    verdict = ie.instrument_matlab('demo/one.py', ['spectrum', 'fid'], dry=False)
    assert verdict.startswith('ok')

    written = (ie.GENERATED / 'demo' / 'one.m').read_text()
    source = (ie.REFERENCE / 'demo' / 'one.m').read_text()
    assert written == ie.render_matlab(source, ['spectrum', 'fid'])
    assert ie.verify() == 0


def test_upstream_generation_names_the_commit_it_matched(bench, monkeypatch) -> None:
    """The attribution, exercised without touching a real repository.

    `_git` is faked because the checkout is not a fixture: other work shares
    it, so a test must not run git plumbing against it, and a scratch
    repository under tmp/ would test git rather than this function.
    """
    bench.add('one')
    bench.finish()
    old = PRISTINE.format(name='one').replace('disp(spectrum);', 'disp(fid);')

    monkeypatch.setattr(ie, '_git', fake_git(old, {}))
    found = ie.upstream_generation('demo/one.m', old.splitlines())

    # The record keeps the FULL sha and abbreviates only for the reader. That is
    # the whole point of it being a record: `merge-base` is asked about a commit.
    assert found == ie.Generation(GEN_SHA, '2026-04-26', 'an upstream edit')
    assert found.sha == GEN_SHA
    assert found.describe() == f'{GEN_SHA[:7]} (2026-04-26) an upstream edit'
    assert ie.upstream_generation('demo/one.m', ['something else']) is None


def test_upstream_generation_fails_soft_without_git(bench, monkeypatch) -> None:
    monkeypatch.setattr(ie, '_git', lambda *args: None)
    assert ie.upstream_generation('demo/one.m', ['whatever']) is None


def test_git_is_only_ever_read_only(bench, monkeypatch, capsys) -> None:
    """`_git` may grow arguments; none of them may be a writing subcommand.

    `verify` reads a repository it does not own and must never be the reason
    somebody's checkout changed under them. Driven through the case where the
    generation RESOLVES, so all three subcommands the reason path uses -- `log`,
    `show` and the ancestry question -- are actually reached.
    """
    calls: list[tuple[str, ...]] = []
    source_drift_report(bench, monkeypatch, capsys, ANCESTOR, calls=calls)

    assert calls, 'the source-side reason must consult upstream history'
    assert {c[0] for c in calls} == {'log', 'show', 'merge-base'}
    for call in calls:
        assert call[0] in {'log', 'show', 'merge-base'}, call


def test_ancestry_is_MEASURED_and_asked_about_the_full_sha(bench, monkeypatch, capsys) -> None:
    """The defect this replaced: a `startswith` on a 7-character abbreviation.

    Nothing about the two SHAs' text says how they are related, so the only way
    the report can name a relation is to ask git -- with a commit, not with a
    prefix of one.
    """
    calls: list[tuple[str, ...]] = []
    source_drift_report(bench, monkeypatch, capsys, ANCESTOR, calls=calls)

    asked = [c for c in calls if c[0] == 'merge-base']
    assert asked, 'the relation to the baseline must be measured, not inferred from the SHA text'
    for call in asked:
        assert {call[2], call[3]} == {GEN_SHA, BASE_SHA}, call
        assert GEN_SHA[:7] not in (call[2], call[3]), 'asked about an abbreviation, not a commit'
    # Both directions, because one question cannot separate ancestor from
    # descendant from the same commit.
    assert (GEN_SHA, BASE_SHA) in [(c[2], c[3]) for c in asked]
    assert (BASE_SHA, GEN_SHA) in [(c[2], c[3]) for c in asked]


def test_a_generation_older_than_the_baseline_reads_ANCESTOR(bench, monkeypatch, capsys) -> None:
    out = source_drift_report(bench, monkeypatch, capsys, ANCESTOR)
    assert f'an ANCESTOR of the recorded baseline {BASE_SHA[:7]}' in out


def test_a_generation_NEWER_than_the_baseline_reads_DESCENDANT(bench, monkeypatch, capsys) -> None:
    """A generation newer than the baseline is a DESCENDANT, never OLDER.

    `upstream_generation` walks `git log --follow` from HEAD, so a match is an
    ancestor of HEAD and of nothing else by construction. A copy regenerated
    after the last sync and then overtaken by a further upstream edit is NEWER
    than the baseline, and calling it OLDER points the repair at the wrong end
    of the history.
    """
    out = source_drift_report(bench, monkeypatch, capsys, DESCENDANT)
    assert f'a DESCENDANT of the recorded baseline {BASE_SHA[:7]}' in out
    assert 'OLDER' not in out


def test_a_generation_that_IS_the_baseline_says_so(bench, monkeypatch, capsys) -> None:
    out = source_drift_report(bench, monkeypatch, capsys, SAME_COMMIT)
    assert f'which IS the recorded baseline {BASE_SHA[:7]}' in out


def test_a_generation_on_neither_side_of_the_baseline_says_NEITHER(bench, monkeypatch, capsys) -> None:
    out = source_drift_report(bench, monkeypatch, capsys, DIVERGED)
    assert f'NEITHER an ancestor nor a descendant of the recorded baseline {BASE_SHA[:7]}' in out


def test_an_unanswerable_ancestry_reads_UNMEASURED(bench, monkeypatch, capsys) -> None:
    """Exit 128 is an ERROR, not a no.

    A baseline SHA the repository does not have answers neither question, and
    folding that into "not an ancestor" is how a check comes to state a relation
    it never established.
    """
    out = source_drift_report(bench, monkeypatch, capsys, UNANSWERABLE)
    assert f'its relation to the recorded baseline {BASE_SHA[:7]} is UNMEASURED' in out
    assert 'ANCESTOR' not in out
    assert 'DESCENDANT' not in out


def test_no_recorded_baseline_claims_NOTHING_about_one(bench, monkeypatch, capsys) -> None:
    """A missing `upstream_baseline.txt` claims no relation to a baseline, OLDER least of all.

    The empty ancestry dict is the assertion: reaching git at all would raise
    KeyError, so this also proves the question is not asked when there is
    nothing to ask it about.
    """
    out = source_drift_report(bench, monkeypatch, capsys, {}, baseline=None)
    assert 'NO baseline is recorded in upstream_baseline.txt' in out
    assert 'OLDER' not in out
    assert 'ANCESTOR' not in out


def test_a_comment_only_baseline_file_claims_NOTHING_about_one(bench, monkeypatch, capsys) -> None:
    """The file exists and records nothing, which is the same state as no file."""
    out = source_drift_report(bench, monkeypatch, capsys, {}, baseline='# nothing recorded yet\n\n')
    assert 'NO baseline is recorded in upstream_baseline.txt' in out
    assert 'OLDER' not in out


def test_one_cause_is_reported_as_one_line_and_NOT_numbered(bench, monkeypatch, capsys) -> None:
    """A single line MEANS a single cause, which is what makes the numbering readable."""
    out = source_drift_report(bench, monkeypatch, capsys, ANCESTOR)
    assert 'causes, ALL of them' not in out
    assert out.count('DRIFTED       demo/one.m') == 1


def test_a_non_OK_row_ALSO_reports_the_pristine_that_moved(bench, capsys) -> None:
    """Two causes, two repairs, and the manifest status is only the first of them.

    `apply` would not write this copy at all -- that is the status. It is ALSO
    stale against a pristine `.m` that moved underneath it, which is a corpus
    re-run rather than a manifest edit. Reporting the status alone would send a
    reader to fix the manifest and leave the copy just as stale as it was.
    """
    stem = bench.add('one', status='RANDOM')
    bench.generate(stem)
    bench.repoint_pristine(stem, PRISTINE.format(name='one').replace('disp(spectrum);', 'disp(fid);'))
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert '2 causes, ALL of them:' in out
    assert '(1) the manifest now says status RANDOM' in out
    assert '(2) the pristine text changed' in out


def test_an_uninstrumentable_copy_ALSO_reports_a_hand_edited_block(bench, capsys) -> None:
    """The other pairing a reason that stops at the first cause would drop.

    With no key list there is nothing to render, and the source comparison
    needs the block to be findable -- so a copy both uninstrumentable AND
    hand-edited would report only the insertion point, and say nothing at all
    about the hand edit that a human has to adjudicate.
    """
    stem = bench.add('one', python=PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE)
    copy = bench.generate(stem)
    copy.write_text(copy.read_text().replace(ie.BLOCK_HEADER[0], '% somebody rewrote this by hand'))
    bench.finish()

    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert '2 causes, ALL of them:' in out
    assert '(1) no declared key is in scope in one()' in out
    assert '(2) no capture block in the shape this script writes' in out


# --- `apply` and `plan`: what they write, what they say, what they exit with ---
#
# `run()` returns the exit code, and the summary counts each SIDE of a row: both are behaviour, and both
# are held here.


def batch_of(bench, *stems) -> Path:
    """A batch file naming those examples, in the shape `read_batch` parses."""
    path = bench.work / 'batch.txt'
    path.write_text(''.join(f'{stem}.py\n' for stem in stems))
    return path


def test_apply_reports_the_two_SIDES_separately(bench, capsys) -> None:
    """`apply`'s summary counts what it wrote on each side, so a run that writes copies says so.

    The Python example is edited once and skipped ever after; the MATLAB copy is
    rebuilt from the pristine `.m` every time, by design. Booking the row by the
    Python side alone therefore reports the steady state -- a corpus already
    instrumented -- as though nothing had happened.
    """
    stem = bench.add('one', python=PYTHON_UNINSTRUMENTED)
    bench.finish()

    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 1 python example(s), 1 matlab copy(ies), 0 untouched' in capsys.readouterr().out

    # Second time round: the Python side is done, the copy is rebuilt anyway, which is the state the whole
    # corpus is in
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 0 python example(s), 1 matlab copy(ies), 0 untouched' in capsys.readouterr().out


def test_a_copy_that_cannot_be_written_is_BLOCKED_and_gates(bench, capsys) -> None:
    """`skip` is the manifest declining to ask; BLOCKED is being asked and failing.

    Merged under one counter, five unwritten copies read as `5 skipped`, which
    is indistinguishable from five rows nobody wanted instrumented.
    """
    stem = bench.add('one', python=PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE)
    bench.finish()

    assert ie.run(batch_of(bench, stem), dry=False) == 1
    out = capsys.readouterr().out
    assert 'BLOCKED  demo/one.py: no declared key is in scope in one()' in out
    assert ', 1 BLOCKED,' in out
    assert not (bench.work / 'Validation' / 'matlab-examples' / 'demo' / 'one.m').exists()


def test_a_status_that_is_not_OK_is_skip_and_does_NOT_gate(bench, capsys) -> None:
    """The other half of the distinction: nobody asked for this copy."""
    stem = bench.add('one', status='NOPAIR')
    bench.finish()

    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'skip  demo/one.py: status NOPAIR' in capsys.readouterr().out


def test_plan_writes_nothing_and_gates_the_same_way(bench, capsys) -> None:
    """A dry run exists to say whether the batch can be applied. It has to say no."""
    good = bench.add('one', python=PYTHON_UNINSTRUMENTED)
    bad = bench.add('two', python=PYTHON_WITH_A_KEY_ONLY_IN_A_NESTED_SCOPE)
    bench.finish()

    assert ie.run(batch_of(bench, good, bad), dry=True) == 1
    assert 'WOULD WRITE: 1 python example(s), 1 matlab copy(ies), 0 untouched, 1 BLOCKED' in capsys.readouterr().out
    assert not (bench.work / 'Validation' / 'matlab-examples').exists()
    assert 'spinach_capture(' not in (bench.work / 'src' / 'spintropy' / 'examples' / 'demo' / 'one.py').read_text()


def test_what_apply_writes_is_what_verify_calls_current(bench, capsys) -> None:
    """The two halves meet: `apply` writes, `verify` re-renders, and they agree.

    Worth an assertion rather than an argument. `render_matlab` being the one
    definition is what makes `verify` exact, and a second caller reaching the
    key list by a different route would break that silently.
    """
    stem = bench.add('one', python=PYTHON_WITH_TRAILING_HELPER)
    bench.finish()

    assert ie.run(batch_of(bench, stem), dry=False) == 0
    capsys.readouterr()
    assert ie.verify() == 0
    assert '1  current' in capsys.readouterr().out


# --- The key grammar (R1), the MATLAB insertion point (R2), the capture point (R3) ---
#
# The synthetic cases first, on the bench; then the real-file cases (R12),
# which read the tracked tree and write only to a sandbox under tmp/.

# A file-named function, then a local function after it. Before the file's LAST `end`, the helper's,
# neither declared key exists, and MATLAB would stop there with "Unrecognized function or variable".
PRISTINE_WITH_A_LOCAL_FUNCTION = """% A demonstration example with a local function after it.
%
% somebody@example.org

function {name}()

spectrum=1; fid=2;
disp(helper(spectrum));

end

function out=helper(x)

out=x+1;

end
"""

# An example whose declared result exists only inside a local function, which
# the main function calls in a loop: the shape of top_q_nutation_ensemble_b1_r.
PRISTINE_WITH_THE_RESULT_IN_A_HELPER = """% A demonstration example whose result exists only inside a local function.
%
% somebody@example.org

function {name}()

for n=1:2
    profile(n);
end

end

function profile(nu)

offsets=nu*[1 2 3];
dnp=offsets.^2;

end
"""

# Its port: the main function binds neither key, the helper binds both.
PYTHON_WITH_THE_RESULT_IN_A_HELPER = """def {name}():
    for n in range(2):
        _profile(n)


def _profile(nu):
    offsets = [nu, 2 * nu, 3 * nu]
    dnp = [offset**2 for offset in offsets]
"""

# An uninstrumented example that binds a list and two names whose generated
# capture names would collide: `a{1}` and `a_1` both generate `a_1`.
PYTHON_WITH_CELLS = """def {name}():
    levels = [1, 2]
    a = [3]
    a_1 = 4
    spectrum = levels[0] + a[0] + a_1
"""

#: A column-0 MATLAB function line, and the name it declares after any outputs.
DECLARED_FUNCTION = re.compile(r'function\s+(?:\[[^\]]*\]\s*=\s*|\w+\s*=\s*)?(\w+)')


def call_line(lines: list[str]) -> int:
    """The index of the one line of a copy that opens its capture call."""
    # The renderer writes the call at column 0, once
    starts = [index for index, line in enumerate(lines) if line.startswith('spinach_capture(')]
    assert len(starts) == 1, f'{len(starts)} lines open a capture call, where `apply` writes one'
    return starts[0]


def function_holding(lines: list[str], index: int) -> str:
    """The name the nearest column-0 `function` line at or above `index` declares."""
    # Upwards from the line, to the first function line
    for line in reversed(lines[: index + 1]):
        declared = DECLARED_FUNCTION.match(line)
        if declared is not None:
            return declared.group(1)
    raise AssertionError(f'no column-0 function line at or above line {index + 1}')


def python_capture_keywords(text: str) -> dict[str, dict[str, str]]:
    """Each top-level function's capture call, read with `ast`: keyword name to its value as Python source."""
    # Every call in each top-level def's body, nested blocks included
    found: dict[str, dict[str, str]] = {}
    for function in ast.parse(text).body:
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'spinach_capture':
                found[function.name] = {keyword.arg or '**': ast.unparse(keyword.value) for keyword in node.keywords}
    return found


@pytest.mark.parametrize(
    ('key', 'base', 'name', 'python', 'matlab'),
    [
        ('levels{2}', 'levels', 'levels_2', 'levels[1]', 'levels{2}'),
        ('answers{2}.obs', 'answers', 'answers_2_obs', "answers[1]['obs']", 'answers{2}.obs'),
        ('fid', 'fid', 'fid', 'fid', 'fid'),
        ('deer_num.deer_trace', 'deer_num', 'deer_num_deer_trace', "deer_num['deer_trace']", 'deer_num.deer_trace'),
    ],
    ids=['cell-element', 'field-of-a-cell-element', 'plain', 'dotted'],
)
def test_a_key_names_a_variable_a_field_of_one_or_a_cell_element(
    key: str, base: str, name: str, python: str, matlab: str
) -> None:
    """R1. The index stays 1-based in the key and the name, and only Python's expression subtracts one.

    The last two rows are the keys the manifest held before the grammar, which
    must render exactly as they always did.
    """
    # The variable it is rooted at, its generated name, and its expression on each side
    assert ie.key_base(key) == base
    assert ie.key_name(key) == name
    assert ie.key_expr_python(key) == python
    assert ie.key_expr_matlab(key) == matlab


@pytest.mark.parametrize(
    ('keys', 'named'),
    [('levels{0}', ['levels{0}']), ('levels{x}', ['levels{x}']), ('a{1},a_1', ['a{1}', 'a_1'])],
    ids=['zero-index', 'non-integer-index', 'one-generated-name-for-two-keys'],
)
def test_a_key_apply_cannot_render_fails_its_row_and_nothing_is_written(bench, capsys, keys, named) -> None:
    """R1. A key outside the grammar, or two keys with one generated name, is a FAIL that names the key.

    Every name the keys are rooted at is bound in the example, so the scope
    filter has nothing to drop and only the grammar can refuse the row.
    """
    # The example as it stands before `apply`
    stem = bench.add('one', keys=keys, python=PYTHON_WITH_CELLS)
    bench.finish()
    example = bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py'
    before = example.read_bytes()

    # `apply` gates, and its one FAIL line names every offending key
    assert ie.run(batch_of(bench, stem), dry=False) == 1
    out = capsys.readouterr().out
    failed = [line for line in out.splitlines() if line.strip().startswith(f'FAIL  {stem}.py:')]
    assert len(failed) == 1, out
    for key in named:
        assert key in failed[0], failed[0]
    assert 'WROTE: 0 python example(s), 0 matlab copy(ies), 0 untouched, 0 BLOCKED, 1 failed' in out

    # Nothing is rendered on either side
    assert example.read_bytes() == before
    assert not (bench.work / 'Validation' / 'matlab-examples' / f'{stem}.m').exists()


def test_the_matlab_call_closes_the_first_function_not_the_files_last(bench, capsys) -> None:
    """R2. In a `.m` with a local function, the call goes before the FIRST function's closing `end`.

    The Python side has a trailing helper too, and both keys are kept: they are
    read from the `def` named after the file, not from the last one.
    """
    # The Python side already carries its call, so `apply` writes the copy alone
    stem = bench.add('one', python=PYTHON_WITH_TRAILING_HELPER, pristine=PRISTINE_WITH_A_LOCAL_FUNCTION)
    bench.finish()
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 0 python example(s), 1 matlab copy(ies)' in capsys.readouterr().out

    # The call is the first function's, both keys in it, and the next lines are its blank and its `end`
    lines = (bench.work / 'Validation' / 'matlab-examples' / f'{stem}.m').read_text().splitlines()
    call = call_line(lines)
    assert function_holding(lines, call) == 'one'
    assert "'spectrum',spectrum" in lines[call] and "'fid',fid" in lines[call]
    assert lines[call + 1 : call + 3] == ['', 'end']
    assert call + 2 < lines.index('function out=helper(x)')

    # `verify` re-renders the copy by the same rule and calls it current
    assert ie.verify() == 0
    assert '1  current' in capsys.readouterr().out


def test_a_capture_point_moves_the_call_into_the_named_helper_on_both_sides(bench, capsys) -> None:
    """R3. A capture-point row names a helper for each side, and `apply` and `verify` both obey it."""
    # The helper example, and its row naming the helper on each side
    stem = bench.add(
        'one',
        keys='offsets,dnp',
        python=PYTHON_WITH_THE_RESULT_IN_A_HELPER,
        pristine=PRISTINE_WITH_THE_RESULT_IN_A_HELPER,
    )
    bench.capture_point(stem, '_profile', 'profile', 'offsets and dnp are locals of the helper on both sides')
    bench.finish()

    # `apply` writes both sides
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 1 python example(s), 1 matlab copy(ies)' in capsys.readouterr().out

    # Python: the call ends the helper, and the main function has none
    written = (bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py').read_text()
    assert python_capture_keywords(written) == {'_profile': {'offsets': 'offsets', 'dnp': 'dnp'}}

    # MATLAB: the call is the helper's, before its closing `end`
    lines = (bench.work / 'Validation' / 'matlab-examples' / f'{stem}.m').read_text().splitlines()
    call = call_line(lines)
    assert function_holding(lines, call) == 'profile'
    assert lines[call] == "spinach_capture('offsets',offsets, 'dnp',dnp);"
    assert lines[call + 1 : call + 3] == ['', 'end']

    # `verify` reads the same row and calls the copy current
    assert ie.verify() == 0
    assert '1  current' in capsys.readouterr().out


def test_without_its_capture_point_the_helper_example_is_blocked(bench, capsys) -> None:
    """R3, from the other side: the row is what makes the helper example instrumentable at all."""
    # The same example, with no row
    stem = bench.add(
        'one',
        keys='offsets,dnp',
        python=PYTHON_WITH_THE_RESULT_IN_A_HELPER,
        pristine=PRISTINE_WITH_THE_RESULT_IN_A_HELPER,
    )
    bench.finish()

    # Neither key exists in the main function, so nothing is written
    assert ie.run(batch_of(bench, stem), dry=False) == 1
    assert 'BLOCKED  demo/one.py: no declared key is in scope in one()' in capsys.readouterr().out
    assert not (bench.work / 'Validation' / 'matlab-examples' / f'{stem}.m').exists()


# The three examples the real-file cases read.
MN3_TRIMER_LEVELS = 'giant_spin/case_studies/ho_twelfth_rank/mn3_trimer_levels.py'
TOP_Q = 'dnp_sol/steady_state/top_q_nutation_ensemble_b1_r.py'
FUMARATE_GLOBAL = 'fitting/fumarate_global.py'

#: mn3_trimer_levels' keys, as its override row declares them: the field grid and one cell element per basis.
MN3_TRIMER_LEVELS_KEYS = ['fields', 'levels{1}', 'levels{2}', 'levels{3}']


@pytest.fixture
def real_tree(monkeypatch: pytest.MonkeyPatch):
    """Every module path pointed at the tree under test, and a sandbox under its tmp/ for what the cases write.

    The tree is read, never written: no case here calls `apply`, the one Python
    call written goes into a sandbox copy of the example, and `verify` judges
    sandbox copies of the tracked copies.
    """
    # The sandbox, under the tree's own tmp/ so that `verify` can name paths relative to it
    scratch = TEST_ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(dir=scratch, prefix='verify-real-'))

    # Every path the script reads, in the tree under test
    monkeypatch.setattr(ie, 'ROOT', TEST_ROOT)
    monkeypatch.setattr(ie, 'LIVE', TEST_ROOT / 'Spinach-main-live')
    monkeypatch.setattr(ie, 'REFERENCE', TEST_ROOT / 'Spinach-main-live' / 'examples')
    monkeypatch.setattr(ie, 'GENERATED', TEST_ROOT / 'Validation' / 'matlab-examples')
    monkeypatch.setattr(ie, 'EXAMPLES', TEST_ROOT / 'src' / 'spintropy' / 'examples')
    monkeypatch.setattr(ie, 'KEYS', TEST_ROOT / 'Validation' / 'corpus' / 'capture_keys.tsv')
    monkeypatch.setattr(ie, 'CAPTURE_POINTS', TEST_ROOT / 'Validation' / 'corpus' / 'capture_points.tsv')
    monkeypatch.setattr(ie, 'CAPTURE_BINDINGS', TEST_ROOT / 'Validation' / 'corpus' / 'capture_bindings.tsv')
    monkeypatch.setattr(ie, 'BASELINE', TEST_ROOT / 'Validation' / 'upstream_baseline.txt')
    monkeypatch.setattr(corpus, 'ROSTER', TEST_ROOT / 'Validation' / 'corpus' / 'roster.txt')
    # No git: a copy that reads current never reaches it, and a drifted one is
    # reported without consulting upstream's history.
    monkeypatch.setattr(ie, '_git', lambda *args: None)

    try:
        yield sandbox
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)


def matlab_path(example: str) -> str:
    """The example's `.m` relative to examples/: the roster's second column, suffix swapped."""
    # Both roster columns carry the .py suffix
    return corpus.m_paths()[example][: -len('.py')] + '.m'


def without_capture_call(text: str) -> str:
    """A `.py` as it was before `apply` wrote its call: every statement that calls the hook removed."""
    # The statements that are a bare call of the hook
    calls = [
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        if getattr(node.value.func, 'id', None) == 'spinach_capture'
    ]
    assert calls, 'the example has no capture call to remove'

    # Their lines removed, from the bottom up so that earlier line numbers stay true
    lines = text.splitlines()
    for node in sorted(calls, key=lambda call: call.lineno, reverse=True):
        assert node.end_lineno is not None
        del lines[node.lineno - 1 : node.end_lineno]
    return '\n'.join(lines) + '\n'


def test_mn3_trimer_levels_keeps_its_cell_elements_where_the_call_goes(real_tree) -> None:
    """R12. The override row's four keys, three of them cell elements, all survive the scope filter."""
    # The manifest declares the four keys
    declared = ie.manifest()[MN3_TRIMER_LEVELS]['keys'].split(',')
    assert declared == MN3_TRIMER_LEVELS_KEYS

    # All four are in scope where the call goes
    kept, dropped = ie.keys_in_scope(MN3_TRIMER_LEVELS, declared)
    assert kept == MN3_TRIMER_LEVELS_KEYS
    assert dropped == []


def test_mn3_trimer_levels_renders_each_level_as_its_cell_element(real_tree) -> None:
    """R12. render_matlab on the pristine `.m` passes `levels{k}` under the name `levels_k`."""
    # The copy as `apply` would render it, from upstream's own .m
    pristine = (ie.REFERENCE / matlab_path(MN3_TRIMER_LEVELS)).read_text(errors='replace')
    rendered = ie.render_matlab(pristine, MN3_TRIMER_LEVELS_KEYS, ie.capture_point(MN3_TRIMER_LEVELS).matlab_function)
    for level in (1, 2, 3):
        assert f"'levels_{level}',levels{{{level}}}" in rendered


def test_mn3_trimer_levels_python_call_binds_each_level_to_its_0_based_element(real_tree, monkeypatch) -> None:
    """R12. `instrument_python` on a sandbox copy of the real `.py`, its call removed, read back with `ast`.

    MATLAB's `levels{1}` is the port's `levels[0]`. A call that bound
    `levels_1` to `levels[1]` would compare the 16-state levels with the
    216-state ones under one name, which a capture run reads as SHAPE_MISMATCH
    only once both sides have run.
    """
    # A sandbox copy of the real example, as it was before `apply` wrote its call
    sandbox_examples = real_tree / 'examples'
    copy = sandbox_examples / MN3_TRIMER_LEVELS
    copy.parent.mkdir(parents=True)
    copy.write_text(without_capture_call((ie.EXAMPLES / MN3_TRIMER_LEVELS).read_text()))
    monkeypatch.setattr(ie, 'EXAMPLES', sandbox_examples)

    # The writer's call, read back: each level bound to its 0-based element
    verdict = ie.instrument_python(MN3_TRIMER_LEVELS, MN3_TRIMER_LEVELS_KEYS, dry=False)
    assert verdict.startswith('ok'), verdict
    assert python_capture_keywords(copy.read_text()) == {
        'mn3_trimer_levels': {
            'fields': 'fields',
            'levels_1': 'levels[0]',
            'levels_2': 'levels[1]',
            'levels_3': 'levels[2]',
        }
    }


def test_top_q_captures_nu_offsets_and_dnp_inside_top_field_profile_b1_r(real_tree) -> None:
    """R12 and R3. The tracked copy, and what `apply` would write now: both put all three keys in the helper.

    Without the capture-point row, the scope filter reads the driver, which
    binds only `nu`, and the call would go into the driver.
    """
    # The tracked copy: all three keys, in top_field_profile_b1_r
    copy = (ie.GENERATED / matlab_path(TOP_Q)).read_text()
    lines = copy.splitlines()
    call = call_line(lines)
    assert lines[call] == "spinach_capture('nu',nu, 'offsets',offsets, 'dnp',dnp);"
    assert function_holding(lines, call) == 'top_field_profile_b1_r'

    # What apply would write: the capture point keeps all three keys and puts the call where the copy has it
    kept, dropped = ie.keys_for(TOP_Q, ie.manifest()[TOP_Q])
    assert kept == ['nu', 'offsets', 'dnp']
    assert dropped == []
    pristine = (ie.REFERENCE / matlab_path(TOP_Q)).read_text(errors='replace')
    assert ie.render_matlab(pristine, kept, ie.capture_point(TOP_Q).matlab_function) == copy


def test_fumarate_global_captures_in_fumarate_global(real_tree) -> None:
    """R12 and R2. The call is the main function's, where `answer` is bound, and not errfun's."""
    # The tracked copy's call is in fumarate_global
    copy = (ie.GENERATED / matlab_path(FUMARATE_GLOBAL)).read_text()
    lines = copy.splitlines()
    call = call_line(lines)
    assert function_holding(lines, call) == 'fumarate_global'

    # What apply would write puts it in the same place
    kept, _ = ie.keys_for(FUMARATE_GLOBAL, ie.manifest()[FUMARATE_GLOBAL])
    assert 'answer' in kept
    pristine = (ie.REFERENCE / matlab_path(FUMARATE_GLOBAL)).read_text(errors='replace')
    assert ie.render_matlab(pristine, kept, ie.capture_point(FUMARATE_GLOBAL).matlab_function) == copy


def test_verify_reads_the_three_real_copies_current(real_tree, monkeypatch, capsys) -> None:
    """R12. `verify` itself, over a sandbox holding byte-for-byte copies of the three tracked copies."""
    # The sandbox's generated tree holds the three copies and nothing else
    generated = real_tree / 'matlab-examples'
    for example in (MN3_TRIMER_LEVELS, TOP_Q, FUMARATE_GLOBAL):
        target = generated / matlab_path(example)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ie.GENERATED / matlab_path(example)).read_bytes())
    monkeypatch.setattr(ie, 'GENERATED', generated)

    # All three read current against the real pristine tree, manifest and capture points
    assert ie.verify() == 0
    out = capsys.readouterr().out
    assert '    3  current' in out
    assert '    0  DRIFTED' in out


# --- The refusals of R2 and R3, and what `apply` and `verify` make of them ---
#
# Each refusal has a case below that a mutant deleting the refusal, or narrowing its condition, fails.


def table_row(*fields: str) -> str:
    """One line of the capture-point table: its fields joined by tabs."""
    return '\t'.join(fields) + '\n'


#: A valid capture-point row for `demo/one.py`, naming a helper on each side.
CAPTURE_POINT_ROW = table_row('demo/one.py', '_profile', 'profile', 'the result is a local of the helper')

#: Tables `capture_points()` refuses, each with the end of the message that names the file and where.
MALFORMED_TABLES = [
    pytest.param('', ': the first line must be the header example TAB python_function', id='empty-file'),
    pytest.param(
        table_row('example', 'python', 'matlab', 'why'), ': the first line must be the header', id='wrong-header'
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '_profile', 'profile'),
        ', line 2: 3 tab-separated fields, where the header names four',
        id='three-fields',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '_profile', 'profile', 'why', 'more'),
        ', line 2: 5 tab-separated fields, where the header names four',
        id='five-fields',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.m', '_profile', 'profile', 'why'),
        ', line 2: demo/one.m is not a roster path, which ends in .py',
        id='not-a-roster-path',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '2profile', 'profile', 'why'),
        ', line 2: 2profile is neither - nor a Python function name',
        id='bad-python-name',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '_profile', '_profile', 'why'),
        ', line 2: _profile is neither - nor a MATLAB function name',
        id='bad-matlab-name',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '-', '-', 'why'),
        ', line 2: both functions are -, so the row changes nothing',
        id='both-defaults',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + table_row('demo/one.py', '_profile', 'profile', ''),
        ', line 2: the why column is empty, and a capture point must say why',
        id='empty-why',
    ),
    pytest.param(
        CAPTURE_POINTS_HEAD + CAPTURE_POINT_ROW + '# a comment is not a row\n' + CAPTURE_POINT_ROW,
        ', line 4: demo/one.py already has a row',
        id='duplicate-row',
    ),
]


def test_a_missing_capture_point_table_stops_the_run(bench) -> None:
    """The table is tracked: a run without it would put each of its examples' calls back in the default function."""
    # The bench's table, removed
    ie.CAPTURE_POINTS.unlink()

    # The stop names the file
    with pytest.raises(SystemExit) as stop:
        ie.capture_points()
    message = str(stop.value.code)
    assert message.startswith(f'{ie.CAPTURE_POINTS} does not exist; it is tracked'), message


@pytest.mark.parametrize(('table', 'expected'), MALFORMED_TABLES)
def test_a_malformed_capture_point_table_stops_the_run_naming_where(bench, table: str, expected: str) -> None:
    """Each of the reader's refusals: a row passed over in silence would move its example's call."""
    # The bench's table, replaced
    ie.CAPTURE_POINTS.write_text(table)

    # The stop names the file, the line where there is one, and what is wrong there
    with pytest.raises(SystemExit) as stop:
        ie.capture_points()
    message = str(stop.value.code)
    assert message.startswith(f'{ie.CAPTURE_POINTS}{expected}'), message


def test_a_malformed_table_stops_apply_and_verify_before_anything_is_written_or_judged(bench, capsys) -> None:
    """The stop reaches both commands at their first OK row, before either writes a file or books a verdict."""
    # An example `apply` would write on both sides, and a table that names it twice
    stem = bench.add('one', python=PYTHON_UNINSTRUMENTED)
    bench.finish()
    ie.CAPTURE_POINTS.write_text(CAPTURE_POINTS_HEAD + CAPTURE_POINT_ROW + CAPTURE_POINT_ROW)
    example = bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py'
    before = example.read_bytes()

    # `apply` stops, and neither side is written
    with pytest.raises(SystemExit) as stop:
        ie.run(batch_of(bench, stem), dry=False)
    assert 'line 3: demo/one.py already has a row' in str(stop.value.code)
    assert example.read_bytes() == before
    assert not (ie.GENERATED / f'{stem}.m').exists()

    # `verify` stops at the copy it reaches, before it prints a verdict
    bench.generate(stem)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        ie.verify()
    assert 'current' not in capsys.readouterr().out


@pytest.mark.parametrize(
    ('lines', 'matlab_function', 'expected'),
    [
        pytest.param(
            ['% a script', 'x=1;', 'disp(x);'], None, 'the .m has no column-0 function line', id='no-function-line'
        ),
        pytest.param(
            ['  function x()', '  end'], None, 'the .m has no column-0 function line', id='indented-function-only'
        ),
        pytest.param(
            ['function one()', 'end'],
            'profile',
            'the .m declares 0 column-0 functions named profile',
            id='capture-function-not-declared',
        ),
        pytest.param(
            ['function one()', 'end', 'function profile(nu)', 'end', 'function profile(nu)', 'end'],
            'profile',
            'the .m declares 2 column-0 functions named profile',
            id='capture-function-declared-twice',
        ),
        pytest.param(
            ['function one()', 'x=1;'],
            None,
            'no line that is `end` alone closes the function on line 1 of the .m',
            id='no-closing-end',
        ),
        pytest.param(
            ['function one()', 'end', 'function profile(nu)', 'x=nu;'],
            'profile',
            'no line that is `end` alone closes the function on line 3 of the .m',
            id='capture-function-without-its-own-end',
        ),
    ],
)
def test_matlab_insertion_index_refuses_a_file_it_cannot_place_the_call_in(
    lines: list[str], matlab_function: str | None, expected: str
) -> None:
    """R2 and R3. Each refusal names what is missing; the last case may not borrow the first function's `end`."""
    # The refusal, and its words
    with pytest.raises(ie.InsertionPointError) as refusal:
        ie.matlab_insertion_index(lines, matlab_function)
    assert str(refusal.value) == expected


# A pristine written as a script: no function line at all.
PRISTINE_WITHOUT_A_FUNCTION = """% A demonstration example written as a script, with no function line.
%
% somebody@example.org

spectrum=1; fid=2;
disp(spectrum);
"""

# A pristine whose function has no closing `end`, which MATLAB allows in a
# file where no function has one. Its function line is line 5.
PRISTINE_WITHOUT_A_CLOSING_END = """% A demonstration example whose function has no closing end.
%
% somebody@example.org

function {name}()

spectrum=1; fid=2;
disp(spectrum);
"""

# A pristine that declares its helper twice, so a capture point naming the
# helper names neither one.
PRISTINE_WITH_A_HELPER_DECLARED_TWICE = """% A demonstration example that declares its helper twice.
%
% somebody@example.org

function {name}()

spectrum=1; fid=2;
profile(spectrum);

end

function profile(nu)

disp(nu);

end

function profile(nu)

disp(-nu);

end
"""


@pytest.mark.parametrize(
    ('pristine', 'matlab_function', 'reason'),
    [
        pytest.param(PRISTINE_WITHOUT_A_FUNCTION, '-', 'the .m has no column-0 function line', id='no-function-line'),
        pytest.param(
            PRISTINE_WITHOUT_A_CLOSING_END,
            '-',
            'no line that is `end` alone closes the function on line 5 of the .m',
            id='no-closing-end',
        ),
        pytest.param(
            PRISTINE,
            'profile',
            'the .m declares 0 column-0 functions named profile',
            id='capture-function-not-declared',
        ),
        pytest.param(
            PRISTINE_WITH_A_HELPER_DECLARED_TWICE,
            'profile',
            'the .m declares 2 column-0 functions named profile',
            id='capture-function-declared-twice',
        ),
    ],
)
def test_apply_fails_a_copy_with_no_insertion_point_and_writes_neither_side(
    bench, capsys, pristine: str, matlab_function: str, reason: str
) -> None:
    """`instrument_matlab`'s FAIL. The Python side is one `apply` would write, and it is not written either."""
    # The example, its MATLAB capture point where the case has one, and the .py as it stands
    stem = bench.add('one', python=PYTHON_UNINSTRUMENTED, pristine=pristine)
    if matlab_function != '-':
        bench.capture_point(stem, '-', matlab_function, 'the MATLAB result is a local of the helper')
    bench.finish()
    example = bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py'
    before = example.read_bytes()

    # `plan` books the row FAIL, naming the reason, says neither side would be written, and gates
    assert ie.run(batch_of(bench, stem), dry=True) == 1
    out = capsys.readouterr().out
    assert f'ml: FAIL: {reason}' in out
    assert 'neither side would be written' in out
    assert 'neither side was written' not in out

    # `apply` does the same, says so, and writes neither side
    assert ie.run(batch_of(bench, stem), dry=False) == 1
    out = capsys.readouterr().out
    assert f'ml: FAIL: {reason}' in out
    assert 'neither side was written' in out
    assert 'WROTE: 0 python example(s), 0 matlab copy(ies), 0 untouched, 0 BLOCKED, 1 failed' in out
    assert example.read_bytes() == before
    assert not (ie.GENERATED / f'{stem}.m').exists()


def test_a_copy_apply_could_no_longer_write_reads_drifted_and_says_why(bench, capsys) -> None:
    """`verify`'s branch for an InsertionPointError: a copy in order, and a capture point its `.m` cannot meet."""
    # A copy written by the default rule, then a capture point naming a function the .m does not declare
    stem = bench.add('one')
    bench.generate(stem)
    bench.capture_point(stem, '-', 'profile', 'the MATLAB result is a local of the helper')
    bench.finish()

    # One cause, said in full, and the gate shut
    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'DRIFTED       demo/one.m' in out
    assert '`apply` would not write this copy: the .m declares 0 column-0 functions named profile' in out
    assert 'causes, ALL of them' not in out
    assert '1  DRIFTED' in out


def test_a_copy_apply_could_no_longer_write_also_reports_a_moved_pristine(bench, capsys) -> None:
    """Two causes, both said: the pristine `.m` lost its closing `end`, which is also a change of its text."""
    # A copy written from the pristine, which then loses its closing end
    stem = bench.add('one')
    bench.generate(stem)
    bench.repoint_pristine(stem, PRISTINE_WITHOUT_A_CLOSING_END.format(name='one'))
    bench.finish()

    # Both causes, numbered
    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert '2 causes, ALL of them:' in out
    assert '(1) `apply` would not write this copy: no line that is `end` alone closes the function on line 5' in out
    assert '(2) the pristine text changed' in out


def test_a_declared_key_outside_the_grammar_makes_the_copy_unmanifested(bench, capsys) -> None:
    """R1 at `verify`: the manifest supplies no key list `apply` could render, so nothing validates the copy."""
    # A copy in order, and a manifest row that now declares a zero cell index
    stem = bench.add('one', keys='spectrum,levels{0}')
    bench.generate(stem)
    bench.finish()

    # unmanifested, which gates, naming the key and the grammar
    assert ie.verify() == 1
    out = capsys.readouterr().out
    assert 'unmanifested  demo/one.m' in out
    assert 'demo/one.py gives up no key list: KeyGrammarError: key levels{0} is outside the key grammar' in out
    assert '1  unmanifested' in out


# Functions that end in a `return` or a `raise`, after which a call never runs:
# the helper a capture point names, whose last line is line 9, and the function
# named after the file, whose last line is line 4.
PYTHON_HELPER_ENDING_IN_A_RETURN = PYTHON_WITH_THE_RESULT_IN_A_HELPER + '    return offsets, dnp\n'
PYTHON_HELPER_ENDING_IN_A_RAISE = PYTHON_WITH_THE_RESULT_IN_A_HELPER + "    raise RuntimeError('never handed back')\n"

PYTHON_ENDING_IN_A_RETURN = """def {name}():
    spectrum = 1
    fid = 2
    return spectrum + fid
"""

PYTHON_ENDING_IN_A_RAISE = """def {name}():
    spectrum = 1
    fid = 2
    raise RuntimeError(spectrum + fid)
"""

# A `return` inside an earlier branch, which leaves the end of the function reachable.
PYTHON_WITH_AN_EARLY_RETURN = """def {name}():
    spectrum = 1
    fid = 2
    if spectrum > fid:
        return
    print(spectrum + fid)
"""


@pytest.mark.parametrize(
    ('python', 'pristine', 'point', 'refusal'),
    [
        pytest.param(
            PYTHON_HELPER_ENDING_IN_A_RETURN,
            PRISTINE_WITH_THE_RESULT_IN_A_HELPER,
            ('_profile', 'profile'),
            '_profile() ends in a `return` on line 9, so a call after it would never run',
            id='helper-return',
        ),
        pytest.param(
            PYTHON_HELPER_ENDING_IN_A_RAISE,
            PRISTINE_WITH_THE_RESULT_IN_A_HELPER,
            ('_profile', 'profile'),
            '_profile() ends in a `raise` on line 9, so a call after it would never run',
            id='helper-raise',
        ),
        pytest.param(
            PYTHON_ENDING_IN_A_RETURN,
            PRISTINE,
            None,
            'one() ends in a `return` on line 4, so a call after it would never run',
            id='main-return',
        ),
        pytest.param(
            PYTHON_ENDING_IN_A_RAISE,
            PRISTINE,
            None,
            'one() ends in a `raise` on line 4, so a call after it would never run',
            id='main-raise',
        ),
    ],
)
def test_a_function_ending_in_a_return_or_a_raise_is_refused_and_neither_side_is_written(
    bench, capsys, python: str, pristine: str, point: tuple[str, str] | None, refusal: str
) -> None:
    """A call after the last statement would never run, and `has_capture_call` would book it instrumented forever."""
    # The example, with the capture point naming the helper where the case has one
    keys = 'offsets,dnp' if point is not None else 'spectrum,fid'
    stem = bench.add('one', keys=keys, python=python, pristine=pristine)
    if point is not None:
        bench.capture_point(stem, point[0], point[1], 'offsets and dnp are locals of the helper on both sides')
    bench.finish()
    example = bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py'
    before = example.read_bytes()

    # `plan` refuses the Python side and gates; the MATLAB side alone could be written, and would not be
    assert ie.run(batch_of(bench, stem), dry=True) == 1
    out = capsys.readouterr().out
    assert f'py: FAIL: {refusal}' in out
    assert 'ml: ok: 2 key(s)' in out
    assert 'neither side would be written' in out

    # `apply` refuses it too, says so, and writes neither side
    assert ie.run(batch_of(bench, stem), dry=False) == 1
    out = capsys.readouterr().out
    assert f'py: FAIL: {refusal}' in out
    assert 'neither side was written' in out
    assert example.read_bytes() == before
    assert not (ie.GENERATED / f'{stem}.m').exists()


def test_an_earlier_return_is_not_a_trailing_one(bench, capsys) -> None:
    """Only the last statement is read: a `return` inside an earlier branch leaves the call reachable."""
    # An example whose function returns early on one branch
    stem = bench.add('one', python=PYTHON_WITH_AN_EARLY_RETURN)
    bench.finish()

    # `apply` writes both sides
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 1 python example(s), 1 matlab copy(ies)' in capsys.readouterr().out

    # The call is the function's last statement, after the branch
    written = ast.parse((bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py').read_text())
    function = next(node for node in written.body if isinstance(node, ast.FunctionDef) and node.name == 'one')
    last = function.body[-1]
    assert isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
    assert getattr(last.value.func, 'id', None) == 'spinach_capture'


# ------------------------------------------------------------- bindings ---

#: A pristine example that shows a result it never names, as `disp(full(relaxation(spin_system)));` does.
PRISTINE_UNNAMED = """% A demonstration example with an unnamed result.

function {name}()

spin_system=1; R_in=2;
disp(full(relaxation(spin_system)));

end
"""

#: Its port, which holds the result in R and has no capture call yet.
PYTHON_UNNAMED = """def {name}():
    spin_system = 1
    R = spin_system + 1
    print(R)
"""


def test_a_binding_is_one_line_in_a_block_of_its_own_above_the_capture_block(bench) -> None:
    """The copy is the pristine lines, the binding block, the capture block: nothing of the .m is rewritten."""
    source = PRISTINE_UNNAMED.format(name='one')
    rendered = ie.render_matlab(source, ['R'], None, [('R', 'relaxation(spin_system)')])
    lines = rendered.splitlines()

    # The binding line sits under its header, and the capture block under that
    at = lines.index(ie.BINDING_HEADER[0])
    assert lines[at - 1] == '' and lines[at : at + 3] == list(ie.BINDING_HEADER)
    assert lines[at + 3 : at + 5] == ['R=relaxation(spin_system);', '']
    assert lines[at + 5] == ie.BLOCK_HEADER[0]
    assert lines[at + 8] == "spinach_capture('R',R);"

    # Taken apart again, it is the pristine source, the call and the binding
    was_source, was_call = ie.split_block(rendered)
    assert was_source == source.splitlines()
    assert was_call == ["spinach_capture('R',R);"]
    assert ie.binding_lines(rendered) == ['R=relaxation(spin_system);']

    # With no binding the copy has no binding block, and its capture block follows the same source lines
    plain = ie.render_matlab(source, ['R'])
    assert ie.BINDING_HEADER[0] not in plain and ie.binding_lines(plain) is None
    assert ie.block_index(plain) == ie.block_index(rendered)


def test_apply_writes_the_binding_and_verify_reads_the_copy_current(bench, capsys) -> None:
    """A row of the binding table reaches the copy through `apply`, and `verify` re-renders it the same way."""
    stem = bench.add('one', keys='R', python=PYTHON_UNNAMED, pristine=PRISTINE_UNNAMED)
    bench.binding(stem, 'R', 'relaxation(spin_system)')
    bench.finish()

    assert ie.run(batch_of(bench, stem), dry=False) == 0
    assert 'WROTE: 1 python example(s), 1 matlab copy(ies)' in capsys.readouterr().out
    copy = (ie.GENERATED / f'{stem}.m').read_text()
    assert 'R=relaxation(spin_system);' in copy.splitlines()
    assert ie.verify() == 0


def test_a_changed_binding_reads_drifted_and_is_named_as_the_cause(bench, capsys) -> None:
    """The table is an input of the rendering, so a copy written under another expression has drifted."""
    stem = bench.add('one', keys='R', python=PYTHON_UNNAMED, pristine=PRISTINE_UNNAMED)
    bench.binding(stem, 'R', 'relaxation(spin_system)')
    bench.finish()
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    capsys.readouterr()

    # The expression changes under the copy
    ie.CAPTURE_BINDINGS.write_text(
        CAPTURE_BINDINGS_HEAD + table_row(f'{stem}.py', 'R', 'full(relaxation(spin_system))', 'why')
    )
    assert ie.verify() == 1
    assert 'the bindings of capture_bindings.tsv changed' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('keys', 'name', 'refusal'),
    [
        ('R', 'Q', 'binds Q, which no declared key in scope captures'),
        ('R,spin_system', 'spin_system', 'binds spin_system, which the .m already assigns'),
        ('R,R_in', 'R_in', 'binds R_in, which the .m already assigns'),
    ],
    ids=['no-key', 'assigned-first', 'assigned-later-on-the-line'],
)
def test_a_binding_the_copy_cannot_carry_fails_the_row_and_writes_neither_side(
    bench, capsys, keys: str, name: str, refusal: str
) -> None:
    """A bound name nothing captures, or one the .m assigns itself, fails the row before either side is written."""
    python = PYTHON_UNNAMED.replace('    print(R)', '    R_in = 2\n    print(R, R_in)')
    stem = bench.add('one', keys=keys, python=python, pristine=PRISTINE_UNNAMED)
    bench.binding(stem, name, 'relaxation(spin_system)')
    bench.finish()
    example = bench.work / 'src' / 'spintropy' / 'examples' / f'{stem}.py'
    before = example.read_bytes()

    assert ie.run(batch_of(bench, stem), dry=False) == 1
    assert refusal in capsys.readouterr().out
    assert example.read_bytes() == before
    assert not (ie.GENERATED / f'{stem}.m').exists()


def test_the_assignment_check_reads_assignments_and_nothing_else() -> None:
    """A comparison, a longer name, a field of another variable and a comment do not assign the name; these forms do."""
    keys, bind = ['R'], [('R', 'relaxation(spin_system)')]
    for harmless in ('if R==2, end', 'R2=1;', 'out.R=1;', '% R=1;', 'x=1; % then R=2', 'aR=3;'):
        ie.check_bindings(f'function one()\n{harmless}\nend\n', keys, bind)
    for assigning in ('R=1;', 'x=1; R = 2;', 'R(3)=1;', 'R{2}=1;', '[a,R]=size(x);', '[R,~]=eig(x);'):
        with pytest.raises(ie.BindingError, match='already assigns'):
            ie.check_bindings(f'function one()\n{assigning}\nend\n', keys, bind)


#: Binding tables `capture_bindings()` refuses, each with the end of the message that names the file and where.
MALFORMED_BINDINGS = [
    pytest.param('', ': the first line must be the header example TAB name', id='empty-file'),
    pytest.param(
        table_row('example', 'name', 'expression', 'why'), ': the first line must be the header', id='wrong-header'
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.py', 'R', 'f(x)'),
        ', line 2: 3 tab-separated fields',
        id='three-fields',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.m', 'R', 'f(x)', 'why'),
        ', line 2: demo/one.m is not a roster path',
        id='not-a-roster-path',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.py', '2R', 'f(x)', 'why'),
        ', line 2: 2R is not a MATLAB variable name',
        id='bad-name',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.py', 'R', 'f(x); g(x)', 'why'),
        ', line 2: the expression is empty, or holds',
        id='two-statements',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.py', 'R', '', 'why'),
        ', line 2: the expression is empty, or holds',
        id='no-expression',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD + table_row('demo/one.py', 'R', 'f(x)', ''),
        ', line 2: the why column is empty',
        id='no-why',
    ),
    pytest.param(
        CAPTURE_BINDINGS_HEAD
        + table_row('demo/one.py', 'R', 'f(x)', 'why')
        + '# a comment is not a row\n'
        + table_row('demo/one.py', 'R', 'g(x)', 'why'),
        ', line 4: demo/one.py already binds R',
        id='bound-twice',
    ),
]


@pytest.mark.parametrize(('table', 'expected'), MALFORMED_BINDINGS)
def test_a_malformed_binding_table_stops_the_run_naming_where(bench, table: str, expected: str) -> None:
    """Each of the reader's refusals: a row passed over in silence leaves a copy capturing a variable nothing binds."""
    ie.CAPTURE_BINDINGS.write_text(table)
    with pytest.raises(SystemExit) as stop:
        ie.capture_bindings()
    message = str(stop.value.code)
    assert message.startswith(f'{ie.CAPTURE_BINDINGS}{expected}'), message


def test_a_missing_binding_table_stops_the_run(bench) -> None:
    """The table is tracked: a run without it would write every bound example's copy with no binding line."""
    ie.CAPTURE_BINDINGS.unlink()
    with pytest.raises(SystemExit) as stop:
        ie.capture_bindings()
    assert str(stop.value.code).startswith(f'{ie.CAPTURE_BINDINGS} does not exist; it is tracked')


def test_a_bracketed_list_binds_several_outputs_of_one_call(bench, capsys) -> None:
    """`[r1,r2]` takes two outputs, `~` discards one, and the copy carries the line as written."""
    assert ie.binding_names('R') == ['R']
    assert ie.binding_names('[r1,r2]') == ['r1', 'r2']
    assert ie.binding_names('[r1, ~, t1]') == ['r1', 't1']
    for neither in ('[~]', '[]', '[r1;r2]', 'r1,r2', '[r1,2x]', '[r1,r2'):
        assert ie.binding_names(neither) is None, neither

    # Through `apply` and `verify`, with both names captured
    python = PYTHON_UNNAMED.replace(
        '    R = spin_system + 1\n    print(R)', '    r1 = 1\n    r2 = 2\n    print(r1, r2)'
    )
    stem = bench.add('one', keys='r1,r2', python=python, pristine=PRISTINE_UNNAMED)
    bench.binding(stem, '[r1,r2]', 'relaxan(spin_system)')
    bench.finish()
    assert ie.run(batch_of(bench, stem), dry=False) == 0
    capsys.readouterr()
    copy = (ie.GENERATED / f'{stem}.m').read_text()
    assert '[r1,r2]=relaxan(spin_system);' in copy.splitlines()
    assert "spinach_capture('r1',r1, 'r2',r2);" in copy.splitlines()
    assert ie.verify() == 0


def test_every_name_of_a_bracketed_list_is_checked(bench) -> None:
    """A list is refused when one of its names is captured by no key, or is assigned by the .m itself."""
    source = PRISTINE_UNNAMED.format(name='one')
    ie.check_bindings(source, ['r1', 'r2'], [('[r1,r2]', 'relaxan(spin_system)')])
    with pytest.raises(ie.BindingError, match='binds r2, which no declared key'):
        ie.check_bindings(source, ['r1'], [('[r1,r2]', 'relaxan(spin_system)')])
    with pytest.raises(ie.BindingError, match='binds R_in, which the .m already assigns'):
        ie.check_bindings(source, ['r1', 'R_in'], [('[r1,R_in]', 'relaxan(spin_system)')])


def test_a_name_bound_twice_across_rows_or_inside_a_list_stops_the_run(bench) -> None:
    """One output cannot be named twice, in one list or in two rows of one example."""
    for table, expected in (
        (table_row('demo/one.py', '[r1,r1]', 'f(x)', 'why'), ', line 2: [r1,r1] names an output twice'),
        (
            table_row('demo/one.py', '[r1,r2]', 'f(x)', 'why') + table_row('demo/one.py', 'r2', 'g(x)', 'why'),
            ', line 3: demo/one.py already binds r2',
        ),
    ):
        ie.CAPTURE_BINDINGS.write_text(CAPTURE_BINDINGS_HEAD + table)
        with pytest.raises(SystemExit) as stop:
            ie.capture_bindings()
        assert str(stop.value.code).startswith(f'{ie.CAPTURE_BINDINGS}{expected}'), stop.value.code


def test_two_bindings_of_one_example_keep_the_tables_order(bench) -> None:
    """An example may bind more than one result, and the copy binds them in the order of the rows."""
    ie.CAPTURE_BINDINGS.write_text(
        CAPTURE_BINDINGS_HEAD
        + table_row('demo/one.py', 'R', 'f(x)', 'why')
        + table_row('demo/one.py', 'Q', 'g(x)', 'why')
    )
    assert ie.capture_bindings() == {'demo/one.py': [('R', 'f(x)'), ('Q', 'g(x)')]}
