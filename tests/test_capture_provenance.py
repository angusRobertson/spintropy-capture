"""The reserved `spintropy_provenance` key, from both writers through both comparators.

A capture records which generation of which source produced it. Four things then
have to hold, and this file holds them apart because they fail differently:

* the comparators must not SEE it. It is text where every other key is an array,
  so `compare_captures.py` would hand a string to `.astype(np.float64)`, and
  `compare_corpus.py` would report a key one side has and the other does not --
  a spurious disagreement in the parity table, from metadata.
* `compare_corpus.py captures` must READ it, and act on it exactly three ways:
  silent when the hash matches, exit 1 when it does not, and a count -- never a
  gate -- when there is no hash to check. A capture written before the key
  existed has no hash, so a gate there would fail every such capture.
* neither comparator may DIE on it. A capture that will not open is routine --
  `run_capped` kills a MATLAB process group mid-`save` and leaves a partial HDF5
  file behind -- and the audit walks every capture, so one bad file must cost
  its own verdict and no other. It must also NAME itself: an operator handed
  `BadZipFile: File is not a zip file` and hundreds of candidates is worse off
  than one handed no audit at all. THAT HOLDS FOR BOTH FILES A VERDICT OPENS:
  the capture, and the SOURCE it is hashed against, since a source that exists
  and will not read -- a directory at the path, a mode-000 file, any `OSError`
  -- would crash the whole audit from the other side of the comparison.
* the `.m` side must be joined through the ROSTER. Its two columns can name
  different paths for one example, and a suffix swap on the first column then
  looks where no `.m` is.

The fixtures are built here rather than taken from `Validation/`, because the
interesting cases are ones no capture on disk is in yet.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))

import compare_captures  # noqa: E402
import compare_corpus  # noqa: E402
from compare_corpus import PROVENANCE_KEY  # noqa: E402

# The source a well-formed block claims to describe. The digest is COMPUTED, not
# transcribed: a hard-coded one would be a second implementation of the thing
# under test, and a wrong one would fail for a reason that is not the comparator's.
SOURCE_BYTES = b'source\n'
SOURCE_SHA = hashlib.sha256(SOURCE_BYTES).hexdigest()


def block_for(digest: str, path: str = 'src/spintropy/examples/fake/one.py') -> str:
    """The reserved value both writers emit, with the hash field varied."""
    return f'schema=1\nsource_path={path}\nsource_sha256={digest}\ncaptured_utc=2026-08-18T13:20:00Z\n'


@pytest.fixture
def sandbox() -> Iterator[Path]:
    """A throwaway tree under the REPO's tmp/, not pytest's tmp_path.

    `tmp_path` lands under /tmp, on the root disk of whatever machine runs the
    suite, which other users share and which can fill; tmp/ keeps the files on
    the repository's own disk.
    """
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='capture-provenance-', dir=scratch))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_npz(path: Path, arrays: dict[str, np.ndarray], block: str | None = None) -> None:
    """A Python-side capture: `np.savez_compressed` stores a str as a 0-d <U array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = dict(arrays)
    if block is not None:
        payload[PROVENANCE_KEY] = np.array(block)
    np.savez_compressed(path, **payload)


def write_mat(path: Path, arrays: dict[str, np.ndarray], block: str | None = None) -> None:
    """A MATLAB-side capture, in the shapes `save -v7.3` actually produces.

    HDF5 holds the transpose of MATLAB's column-major layout, and a char row
    vector arrives as an (n, 1) uint16 dataset -- one code point per character.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as handle:
        for key, value in arrays.items():
            handle[key] = np.asarray(value).T
        if block is not None:
            handle[PROVENANCE_KEY] = np.array([[ord(c)] for c in block], dtype=np.uint16)


# --------------------------------------------------------------------- decoding


def test_decode_the_python_writer_form() -> None:
    """`np.array(str)` is 0-d and dtype kind 'U'."""
    block = block_for(SOURCE_SHA)
    assert compare_corpus.decode_provenance(np.array(block)) == block


def test_decode_the_matlab_writer_form() -> None:
    """A char row vector through -v7.3 and h5py: uint16 code points, shape (n, 1)."""
    block = block_for(SOURCE_SHA)
    raw = np.array([[ord(c)] for c in block], dtype=np.uint16)
    assert compare_corpus.decode_provenance(raw) == block
    # load_mat transposes on the way past, so the decoder must not care.
    assert compare_corpus.decode_provenance(raw.T) == block


def test_decode_refuses_what_it_cannot_read() -> None:
    """A float array is not text, and saying so beats returning something."""
    with pytest.raises(TypeError, match=PROVENANCE_KEY):
        compare_corpus.decode_provenance(np.array([1.5, 2.5]))


def test_parse_splits_on_the_first_equals_only() -> None:
    """`unavailable:unreadable-PermissionError` is a value the Python writer emits."""
    fields = compare_corpus.parse_provenance(block_for('unavailable:unreadable-OSError'))
    assert fields['schema'] == '1'
    assert fields['source_sha256'] == 'unavailable:unreadable-OSError'
    assert fields['captured_utc'] == '2026-08-18T13:20:00Z'


def test_parse_of_no_block_is_no_fields() -> None:
    assert compare_corpus.parse_provenance(None) == {}


# ---------------------------------------------------------------- the strip


ARRAYS = {'fid': np.arange(6.0).reshape(2, 3), 'spectrum': np.array([1.0 + 2.0j, 3.0 - 4.0j])}


def test_load_npz_lifts_the_key_out_and_hands_it_back(sandbox: Path) -> None:
    block = block_for(SOURCE_SHA)
    write_npz(sandbox / 'with.npz', ARRAYS, block)
    write_npz(sandbox / 'without.npz', ARRAYS)

    kept, recorded = compare_corpus.load_npz(sandbox / 'with.npz')
    bare, absent = compare_corpus.load_npz(sandbox / 'without.npz')

    assert recorded == block
    assert absent is None
    assert set(kept) == set(ARRAYS) == set(bare)
    for key in ARRAYS:
        assert np.array_equal(kept[key], ARRAYS[key])


def test_load_mat_lifts_the_key_out_and_still_transposes_the_rest(sandbox: Path) -> None:
    block = block_for(SOURCE_SHA)
    write_mat(sandbox / 'with.mat', ARRAYS, block)

    kept, recorded = compare_corpus.load_mat(sandbox / 'with.mat')

    assert recorded == block
    assert set(kept) == set(ARRAYS)
    # The provenance is decoded, not transposed; everything else is transposed
    # back out of HDF5's column-major storage.
    assert np.array_equal(kept['fid'], ARRAYS['fid'])


@pytest.mark.parametrize('py_has', [False, True])
@pytest.mark.parametrize('ml_has', [False, True])
def test_the_reserved_key_changes_no_verdict(sandbox: Path, py_has: bool, ml_has: bool) -> None:
    """All four presence combinations must give the SAME row as neither side.

    The one-sided cases are the dangerous ones: unstripped, they book the key as
    `keys_python_only` or `keys_matlab_only` and the parity table reports a
    disagreement that is metadata rather than physics.
    """
    py_path, ml_path = sandbox / f'p{py_has}{ml_has}.npz', sandbox / f'm{py_has}{ml_has}.mat'
    write_npz(py_path, ARRAYS, block_for(SOURCE_SHA) if py_has else None)
    write_mat(ml_path, ARRAYS, block_for('0' * 64) if ml_has else None)

    baseline_py, baseline_ml = sandbox / 'base.npz', sandbox / 'base.mat'
    write_npz(baseline_py, ARRAYS)
    write_mat(baseline_ml, ARRAYS)

    assert compare_corpus.compare_example(py_path, ml_path) == compare_corpus.compare_example(baseline_py, baseline_ml)
    assert compare_corpus.compare_example(py_path, ml_path)['verdict'] == 'IDENTICAL'
    assert compare_corpus.compare_example(py_path, ml_path)['keys_compared'] == '2'


def test_compare_captures_ignores_the_reserved_key(sandbox: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Two runs of one unchanged example differ in the block, and agree on the science.

    The block carries `captured_utc`, so it is never equal between two runs. Left
    in, it would reach `rel_diff` -- and `np.max(np.abs(...))` of a <U array is a
    TypeError, not a verdict.
    """
    base_dir, new_dir = sandbox / 'baseline', sandbox / 'new'
    write_npz(base_dir / 'fake__one.npz', ARRAYS, block_for(SOURCE_SHA))
    write_npz(new_dir / 'fake__one.npz', ARRAYS, block_for(SOURCE_SHA).replace('13:20:00', '19:04:11'))

    argv = sys.argv
    sys.argv = ['compare_captures.py', str(base_dir), str(new_dir)]
    try:
        code = compare_captures.main()
    finally:
        sys.argv = argv

    out = capsys.readouterr().out
    assert code == 0, out
    assert 'arrays compared : 2' in out
    assert PROVENANCE_KEY not in out


# ------------------------------------------------------------- the three verdicts


def build_corpus(
    sandbox: Path,
    monkeypatch: pytest.MonkeyPatch,
    block: str | None,
    source: bytes | None,
    counterpart: str | None = 'fake/one.py',
    others: tuple[str, ...] = (),
) -> None:
    """One roster example, one capture per side, with the tree the audit walks.

    `counterpart` is the roster's SECOND column -- where `instrument_matlab`
    writes the `.m` and therefore the only place the audit may look for it.
    `None` writes a roster with no row for `fake/one.py` at all, which is the
    state its `.m` path cannot be derived from; the `.m` is still written at the
    default path, so a suffix swap would find it and the roster join must not.

    `others` names further examples, all healthy, so a test can prove the audit
    walks PAST a bad capture rather than only past a bad side of one.
    """
    py_data, ml_data = sandbox / 'Validation' / 'python-data', sandbox / 'Validation' / 'matlab-data'
    ml_examples = sandbox / 'Validation' / 'matlab-examples'
    py_source = sandbox / 'src' / 'spintropy' / 'examples' / 'fake' / 'one.py'
    ml_source = ml_examples / ((counterpart or 'fake/one.py')[: -len('.py')] + '.m')

    write_npz(py_data / 'fake__one.npz', ARRAYS, block)
    write_mat(ml_data / 'fake__one.mat', ARRAYS, block)
    if source is not None:
        for path in (py_source, ml_source):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source)

    roster_rows = [] if counterpart is None else [f'fake/one.py\t{counterpart}']
    runtime_rows = ['fake/one.py\t1.0']
    for name in others:
        stem = name[: -len('.py')].replace('/', '__')
        write_npz(py_data / f'{stem}.npz', ARRAYS, block_for(SOURCE_SHA))
        write_mat(ml_data / f'{stem}.mat', ARRAYS, block_for(SOURCE_SHA))
        for path in (sandbox / 'src' / 'spintropy' / 'examples' / name, ml_examples / (name[: -len('.py')] + '.m')):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(SOURCE_BYTES)
        roster_rows.append(f'{name}\t{name}')
        runtime_rows.append(f'{name}\t1.0')

    runtimes = sandbox / 'Validation' / 'runtimes.tsv'
    runtimes.write_text('example\tcompute_s\n' + ''.join(f'{r}\n' for r in runtime_rows), encoding='utf-8')
    roster = sandbox / 'Validation' / 'corpus' / 'roster.txt'
    roster.parent.mkdir(parents=True, exist_ok=True)
    roster.write_text(''.join(f'{r}\n' for r in roster_rows), encoding='utf-8')

    monkeypatch.setattr(compare_corpus, 'ROOT', sandbox)
    monkeypatch.setattr(compare_corpus, 'PY_DATA', py_data)
    monkeypatch.setattr(compare_corpus, 'ML_DATA', ml_data)
    monkeypatch.setattr(compare_corpus, 'MATLAB_EXAMPLES', ml_examples)
    monkeypatch.setattr(compare_corpus, 'PY_RUNTIMES', runtimes)
    monkeypatch.setattr(compare_corpus, 'ML_RUNTIMES', runtimes)
    monkeypatch.setattr(compare_corpus, 'ROSTER', roster)
    # Both point INTO the sandbox so no test can write the real parity table or
    # pick up the real fit declarations.
    monkeypatch.setattr(compare_corpus, 'TABLE', sandbox / 'parity_comparison.tsv')
    monkeypatch.setattr(compare_corpus, 'FIT_COMPARABLES', sandbox / 'fit_comparables.tsv')


def test_matching_hash_is_current_and_silent(sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES)
    freshness = compare_corpus.capture_staleness(['fake/one.py'])
    assert [f.current for f in freshness.values()] == [['fake__one'], ['fake__one']]
    assert compare_corpus.captures() == 0


def test_a_changed_source_is_stale_and_gates(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A capture that outlived its source is stale, and the audit exits 1."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), b'source, edited since\n')
    freshness = compare_corpus.capture_staleness(['fake/one.py'])
    stem, recorded, current = freshness['python'].stale[0]
    assert (stem, recorded) == ('fake__one', SOURCE_SHA)
    assert current != SOURCE_SHA
    assert freshness['python'].current == []

    assert compare_corpus.captures() == 1
    assert 'STALE' in capsys.readouterr().out


def test_a_capture_with_no_block_is_unrecorded_and_does_not_gate(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture written before the block existed is in this state. It must exit 0."""
    build_corpus(sandbox, monkeypatch, None, SOURCE_BYTES)
    freshness = compare_corpus.capture_staleness(['fake/one.py'])
    assert [f.unrecorded for f in freshness.values()] == [['fake__one'], ['fake__one']]
    assert compare_corpus.captures() == 0


def test_an_unavailable_hash_is_unrecorded_not_stale(sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both writers emit `unavailable:<reason>` rather than lose the capture."""
    build_corpus(sandbox, monkeypatch, block_for('unavailable:no-caller-frame'), SOURCE_BYTES)
    freshness = compare_corpus.capture_staleness(['fake/one.py'])
    assert freshness['matlab'].unrecorded == ['fake__one']
    assert freshness['matlab'].stale == []
    assert compare_corpus.captures() == 0


def test_a_vanished_source_is_unverifiable_not_stale(sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded hash with nothing to check it against is not a disagreement."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), None)
    freshness = compare_corpus.capture_staleness(['fake/one.py'])
    assert [f.unverifiable for f in freshness.values()] == [['fake__one'], ['fake__one']]
    assert [f.stale for f in freshness.values()] == [[], []]
    assert compare_corpus.captures() == 0


# ------------------------------------------- a capture that will not open, and one nobody can place


def truncate(path: Path, keep: float = 1 / 3) -> None:
    """Leave a partial file, the way a kill inside `save -v7.3` does."""
    raw = path.read_bytes()
    path.write_bytes(raw[: int(len(raw) * keep)])


def poison(path: Path) -> None:
    """Rewrite the reserved key as float64 -- an array where the decoder needs text."""
    with h5py.File(path, 'a') as handle:
        del handle[PROVENANCE_KEY]
        handle[PROVENANCE_KEY] = np.array([1.5, 2.5])


def test_a_malformed_provenance_value_is_unreadable_and_names_its_file(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed value raises `TypeError: cannot read a float64 array as text`.

    Unguarded, that leaves `captures()` as a bare traceback naming no file, so an
    operator has to bisect the directory to find the one.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    poison(sandbox / 'Validation' / 'matlab-data' / 'fake__one.mat')

    freshness = compare_corpus.capture_staleness(['fake/one.py', 'fake/two.py'])
    stem, reason = freshness['matlab'].unreadable[0]
    assert (stem, freshness['matlab'].unreadable[1:]) == ('fake__one', [])
    assert 'TypeError' in reason and 'float64' in reason
    # The audit walked past it: the other side of the same example, and the
    # other example on the same side, both still get their verdict.
    assert freshness['python'].current == ['fake__one', 'fake__two']
    assert freshness['matlab'].current == ['fake__two']

    assert compare_corpus.captures() == 0
    out = capsys.readouterr().out
    assert '1 unreadable' in out
    assert 'UNREADABLE' in out and 'fake__one' in out


def test_a_truncated_capture_is_unreadable_and_the_audit_completes(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other reachable corruption: `run_capped` kills the process group mid-save."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    truncate(sandbox / 'Validation' / 'python-data' / 'fake__one.npz')
    truncate(sandbox / 'Validation' / 'matlab-data' / 'fake__one.mat')

    freshness = compare_corpus.capture_staleness(['fake/one.py', 'fake/two.py'])
    reasons = {side: dict(v.unreadable) for side, v in freshness.items()}
    assert 'BadZipFile' in reasons['python']['fake__one']
    assert 'OSError' in reasons['matlab']['fake__one']
    assert [f.current for f in freshness.values()] == [['fake__two'], ['fake__two']]

    assert compare_corpus.captures() == 0
    assert '2 unreadable' in capsys.readouterr().out


def test_unreadable_does_not_gate_but_a_genuine_stale_still_does(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two facts in one test, because the risk is that relaxing one relaxes the other."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    truncate(sandbox / 'Validation' / 'python-data' / 'fake__one.npz')
    poison(sandbox / 'Validation' / 'matlab-data' / 'fake__one.mat')

    assert compare_corpus.captures() == 0
    assert '2 unreadable' in capsys.readouterr().out

    # Now edit the source under the one healthy example. Nothing about the two
    # corrupt files changed, and the exit code must.
    (sandbox / 'src' / 'spintropy' / 'examples' / 'fake' / 'two.py').write_bytes(b'edited since\n')
    assert compare_corpus.captures() == 1
    out = capsys.readouterr().out
    assert 'STALE' in out and 'fake__two' in out
    assert '2 unreadable' in out


# ------------------------------------------------------ a SOURCE that will not read


def as_directory(path: Path) -> None:
    """Replace a source with a DIRECTORY. `exists()` is still True; `open()` is not."""
    path.unlink()
    path.mkdir()


def as_mode_000(path: Path) -> None:
    """Leave the source in place and unreadable. `exists()` is True; `open()` raises."""
    path.chmod(0o000)


@pytest.mark.parametrize(
    ('break_source', 'expected'),
    [
        pytest.param(as_directory, 'IsADirectoryError', id='directory'),
        pytest.param(
            as_mode_000,
            'PermissionError',
            id='mode-000',
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root opens a mode-000 file'),
        ),
    ],
)
def test_a_source_that_will_not_read_is_unreadable_and_costs_only_its_own_verdict(
    sandbox: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    break_source: Callable[[Path], None],
    expected: str,
) -> None:
    """A staleness verdict opens TWO files, and both must be guarded.

    Unguarded, a source that EXISTS and will not read aborts every verdict in the
    audit -- no bucket counts, no file named, exit code lost.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    break_source(sandbox / 'src' / 'spintropy' / 'examples' / 'fake' / 'one.py')

    freshness = compare_corpus.capture_staleness(['fake/one.py', 'fake/two.py'])

    stem, reason = freshness['python'].unreadable[0]
    assert (stem, freshness['python'].unreadable[1:]) == ('fake__one', [])
    # The reason names the SOURCE, because the stem names only the capture.
    assert 'src/spintropy/examples/fake/one.py' in reason and expected in reason
    assert freshness['python'].current == ['fake__two']
    assert freshness['python'].stale == []
    # The other side of the same example, and the other example, keep their verdicts.
    assert freshness['matlab'].current == ['fake__one', 'fake__two']

    assert compare_corpus.captures() == 0
    out = capsys.readouterr().out
    assert 'source hash: 3 current' in out and '1 unreadable' in out
    assert 'UNREADABLE' in out and 'fake__one' in out


def test_a_matlab_source_that_will_not_read_is_unreadable_at_its_roster_path(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The `.m` is hashed by the same call, so the guard has to reach through the roster join."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, counterpart='upstream/layout/one.py')
    as_directory(sandbox / 'Validation' / 'matlab-examples' / 'upstream' / 'layout' / 'one.m')

    freshness = compare_corpus.capture_staleness(['fake/one.py'])

    stem, reason = freshness['matlab'].unreadable[0]
    assert stem == 'fake__one'
    assert 'Validation/matlab-examples/upstream/layout/one.m' in reason
    assert freshness['matlab'].current == [] and freshness['matlab'].unverifiable == []
    assert freshness['python'].current == ['fake__one']

    assert compare_corpus.captures() == 0
    assert '1 unreadable' in capsys.readouterr().out


def test_an_unreadable_source_does_not_gate_but_a_genuine_stale_still_does(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Routing a source failure into `unreadable` must not blunt the one gate there is."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    as_directory(sandbox / 'src' / 'spintropy' / 'examples' / 'fake' / 'one.py')

    assert compare_corpus.captures() == 0
    assert '1 unreadable' in capsys.readouterr().out

    # Nothing about the unreadable source changes; the healthy example's does.
    (sandbox / 'src' / 'spintropy' / 'examples' / 'fake' / 'two.py').write_bytes(b'edited since\n')
    assert compare_corpus.captures() == 1
    out = capsys.readouterr().out
    assert 'STALE' in out and 'fake__two' in out
    assert '1 unreadable' in out


def test_build_books_an_unreadable_capture_as_a_row_not_a_traceback(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`build` walks every example, so one partial file must not cost the rest their rows."""
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, others=('fake/two.py',))
    truncate(sandbox / 'Validation' / 'matlab-data' / 'fake__one.mat')

    compare_corpus.build()

    lines = compare_corpus.TABLE.read_text(encoding='utf-8').splitlines()
    rows = {line.split('\t')[0]: dict(zip(compare_corpus.HEADER, line.split('\t'))) for line in lines[1:]}
    assert rows['fake/one.py']['verdict'] == 'UNREADABLE(matlab)'
    assert rows['fake/one.py']['worst_key'].startswith('matlab: OSError')
    assert rows['fake/two.py']['verdict'] == 'IDENTICAL'
    # One row per example and every field present: the exception text is
    # whitespace-collapsed, so it can carry neither a newline nor a tab.
    assert len(lines) == 3
    assert all(len(line.split('\t')) == len(compare_corpus.HEADER) for line in lines)

    out = capsys.readouterr().out
    assert '1 have captures on both sides and were compared' in out
    assert '1 have a capture that would NOT OPEN' in out
    assert 'fake/one.py' in out


# --------------------------------------------------------- the .m is the roster's second column


def test_the_matlab_source_is_resolved_through_the_roster_second_column(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The roster's two columns name different paths for the same example.

    `instrument_matlab` writes the copy at the SECOND column, so that is the only
    place the `.m` is. A suffix swap on the first column looks in a directory
    nothing writes to and books a false `unverifiable`.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, counterpart='upstream/layout/one.py')

    freshness = compare_corpus.capture_staleness(['fake/one.py'])

    assert freshness['matlab'].current == ['fake__one']
    assert freshness['matlab'].unverifiable == []
    assert freshness['matlab'].unresolved == []


def test_an_example_the_roster_does_not_name_is_unresolved_not_skipped(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The `.m` sits at the swapped path, and the roster says nothing about it.

    A suffix swap would find that file and call the capture `current` -- a verdict
    reached by an inference the roster does not support. It is reachable: a
    runtime table can carry an example the roster does not.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), SOURCE_BYTES, counterpart=None)
    assert (sandbox / 'Validation' / 'matlab-examples' / 'fake' / 'one.m').exists()

    freshness = compare_corpus.capture_staleness(['fake/one.py'])

    stem, reason = freshness['matlab'].unresolved[0]
    assert stem == 'fake__one'
    assert 'roster' in reason and 'fake/one.py' in reason
    assert freshness['matlab'].current == []
    # The Python side is the roster's first column and needs no join, so it is
    # untouched by a missing row.
    assert freshness['python'].current == ['fake__one']

    assert compare_corpus.captures() == 0
    out = capsys.readouterr().out
    assert '1 unresolved' in out
    assert 'UNRESOLVED' in out and 'fake__one' in out


def test_an_off_roster_example_is_still_graded_and_gated_on_the_python_side(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An example the roster does not name is still judged on the Python side.

    The Python source is `ROOT/src/spintropy/examples/<example>`, derived straight
    from the runtime-table key, and never consults the roster -- so it cannot land
    in `unresolved` by construction and a missing row costs the `.m` join and
    nothing else: an edited Python source books STALE and exits 1, while the
    MATLAB side is merely `unresolved`.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), b'edited since\n', counterpart=None)

    freshness = compare_corpus.capture_staleness(['fake/one.py'])

    assert [entry[0] for entry in freshness['python'].stale] == ['fake__one']
    assert freshness['python'].unresolved == []
    assert [entry[0] for entry in freshness['matlab'].unresolved] == ['fake__one']
    assert freshness['matlab'].stale == [] and freshness['matlab'].current == []

    assert compare_corpus.captures() == 1
    out = capsys.readouterr().out
    assert '0 current, 1 STALE' in out and '1 unresolved' in out


# ------------------------------------------------------------------- the summary line


def test_the_summary_line_names_every_bucket(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`unverifiable` and `unreadable` belong on the line a reader skims.

    Both are stronger warnings than `unrecorded`, which is on it too: a
    capture recording a real hash whose source has VANISHED is a stored verdict
    about code that is gone, and one that will not open says less than nothing.
    """
    build_corpus(sandbox, monkeypatch, block_for(SOURCE_SHA), None, others=('fake/two.py',))
    truncate(sandbox / 'Validation' / 'python-data' / 'fake__two.npz')

    compare_corpus.captures()

    summary = capsys.readouterr().out.splitlines()[0]
    for bucket in ('current', 'STALE', 'unrecorded', 'unverifiable', 'unreadable', 'unresolved'):
        assert bucket in summary, summary
    assert '2 unverifiable' in summary
    assert '1 unreadable' in summary
