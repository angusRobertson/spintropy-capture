"""The parity metric's roundoff floor, through both comparison tools.

`scripts/compare_corpus.py` scores each captured key by its scale-relative
difference, max|py - ml| / max(max|py|, max|ml|), and the worst key sets the
example's band. That ratio still explodes when the WHOLE output is rounding
error on both sides, because it then divides one rounding error by another.
`quantum_tech/jaynes_cummings_b` captures `pop_3`, the population of a cavity
level its dynamics never reaches: both languages return about 1e-16 there, and
the ratio alone books the example DIFFER while every other output agrees to
2e-14.

The rule: where BOTH sides are below `ROUNDOFF_FLOOR` (1e-12), a key scores its
ABSOLUTE difference max|py - ml|; where the larger side is at least the floor,
it scores the ratio. `scripts/compare_captures.py` imports the same constant
and scores the same way.

Every expected verdict below follows from that rule and from the magnitudes the
arrays are built with. None is read back from the implementation:

  * dust on both sides agrees, and IDENTICAL still means exactly zero;
  * real digits on one side against dust on the other still differ, whichever
    side carries them, so the floor is keyed on the LARGER of the two scales;
  * the constant lies in (5e-13, 1e-12], and a scale of exactly 1e-12 is scored
    relative, as THE METRIC's "at least ROUNDOFF_FLOOR" says;
  * a small output that carries real digits, above the floor, is still scored
    relative where the sides agree absolutely. This is the shape of
    `esr_sol_pulsed/ridme_cu_nitroxide`'s `imag` trace, 9.97e-12 with the
    sides 1.877e-16 apart, which reads LOOSE 1.882e-05;
  * a NaN on one side still books NAN_MISMATCH, and a NaN on both sides is
    still agreement;
  * the two tools give the same band, so a band from one means what it means
    from the other.

The dust arrays carry the magnitudes `pop_3` was measured at, 8.6e-17 on the
Python side and 1.7e-16 on the MATLAB side, with mixed signs.

Scratch trees go under `tmp/`, not pytest's `tmp_path`, which resolves to
`/tmp`.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))

# compare_corpus is imported first, so compare_captures binds the copy this tree holds
import compare_corpus  # noqa: E402
import compare_captures  # noqa: E402

# The magnitudes pop_3 was measured at on each side, with mixed signs
DUST_PY = np.array([8.6e-17, -5.0e-17, 3.0e-17])
DUST_ML = np.array([1.7e-16, 1.2e-16, -1.0e-16])

# An output that carries real digits, agreeing to 1e-14 across the two sides
REAL_PY = np.linspace(0.1, 1.0, 10)
REAL_ML = REAL_PY * (1 + 1e-14)

# ridme_cu_nitroxide's `imag` trace: just above the floor, the sides 1.877e-16 apart
SMALL_PY = np.array([9.97e-12])
SMALL_ML = np.array([9.97e-12 + 1.877e-16])


@pytest.fixture
def sandbox() -> Iterator[Path]:
    """A throwaway directory under the repository's tmp/, removed afterwards."""
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='parity-metric-', dir=scratch))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """A Python-side capture, as `np.savez_compressed` writes one."""
    np.savez_compressed(path, **arrays)


def write_mat(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """A MATLAB-side capture in the layout `save -v7.3` produces: HDF5 holds the transpose."""
    with h5py.File(path, 'w') as handle:
        for key, value in arrays.items():
            handle[key] = np.asarray(value).T


def score(sandbox: Path, python_side: dict[str, np.ndarray], matlab_side: dict[str, np.ndarray]) -> dict[str, str]:
    """One example's row from `compare_example`, which is how `build` reaches the metric."""
    # One capture per side, each in its writer's own format
    python_capture = sandbox / 'example.npz'
    matlab_capture = sandbox / 'example.mat'
    write_npz(python_capture, python_side)
    write_mat(matlab_capture, matlab_side)

    # The row build() would write for the pair
    return compare_corpus.compare_example(python_capture, matlab_capture)


# ------------------------------------------------------------------ the floor, through compare_example


def test_dust_on_both_sides_no_longer_decides_the_verdict(sandbox: Path) -> None:
    """jaynes_cummings_b in miniature: one output with real digits, and one that is rounding error in both languages.

    Without the floor the dust key scores max|py - ml| / max|ml| = 1.7e-16 / 1.7e-16 and sets the
    verdict to DIFFER. With it, the dust scores 1.7e-16 absolute and the real output decides.
    """
    row = score(sandbox, {'real': REAL_PY, 'dust': DUST_PY}, {'real': REAL_ML, 'dust': DUST_ML})
    assert (row['verdict'], row['worst_key']) == ('TIGHT', 'real'), row


@pytest.mark.parametrize(
    ('populated', 'side'),
    [
        pytest.param(1e-3, 'python', id='2a-1e-3-python'),
        pytest.param(1e-3, 'matlab', id='2b-1e-3-matlab'),
        pytest.param(1e-4, 'python', id='2c-1e-4-python'),
        pytest.param(1e-4, 'matlab', id='2d-1e-4-matlab'),
    ],
)
def test_real_digits_against_dust_still_differ_on_either_side(sandbox: Path, populated: float, side: str) -> None:
    """The floor applies only when BOTH sides are below it, so it is keyed on the larger scale.

    The populated side sets the scale, and the dust key scores (populated + dust) / populated,
    which prints as 1.000e+00. Keyed on the smaller of the two scales, or on the dust side's scale
    alone, it would score its absolute difference instead: about 1e-4, LOOSE, or at 1e-3 a DIFFER
    printed as 1.000e-03, since the mixed-sign dust takes it just past the LOOSE ceiling.
    """
    # Real digits on the named side, dust on the other
    python_dust = np.full(3, populated) if side == 'python' else DUST_PY
    matlab_dust = np.full(3, populated) if side == 'matlab' else DUST_ML

    # The dust key decides, at the ratio the populated side's scale gives it
    row = score(sandbox, {'real': REAL_PY, 'dust': python_dust}, {'real': REAL_ML, 'dust': matlab_dust})
    assert (row['verdict'], row['worst_key'], row['max_rel_diff']) == ('DIFFER', 'dust', '1.000e+00'), row


@pytest.mark.parametrize(
    ('python_value', 'matlab_value', 'verdict', 'max_rel_diff'),
    [
        pytest.param(5e-13, 2.5e-13, 'TIGHT', '2.500e-13', id='3a-below-the-floor-scores-absolute'),
        pytest.param(2e-12, 1e-12, 'DIFFER', '5.000e-01', id='3b-above-the-floor-scores-relative'),
        pytest.param(1e-12, 5e-13, 'DIFFER', '5.000e-01', id='3c-at-the-floor-scores-relative'),
    ],
)
def test_the_floor_lies_between_5e_13_and_1e_12(
    sandbox: Path, python_value: float, matlab_value: float, verdict: str, max_rel_diff: str
) -> None:
    """Three one-element keys bracket the constant, and fix its boundary, by the verdicts they read.

    A scale of 5e-13 scores its absolute difference, so the floor is above 5e-13. Scales of 2e-12
    and of exactly 1e-12 score the ratio, so the floor is at most 1e-12, and a scale equal to it is
    scored relative: THE METRIC takes the ratio when the scale is at least ROUNDOFF_FLOOR.
    """
    row = score(sandbox, {'k': np.array([python_value])}, {'k': np.array([matlab_value])})
    assert (row['verdict'], row['max_rel_diff']) == (verdict, max_rel_diff), row


def test_a_small_output_with_real_digits_is_still_scored_relative(sandbox: Path) -> None:
    """ridme_cu_nitroxide's `imag` trace: 9.97e-12 on each side, the two 1.877e-16 apart.

    Its scale is above the floor, so the floor does not reach it, and it scores
    1.877e-16 / 9.97e-12, about 1.88e-05: LOOSE. A floor keyed on the difference rather than on the
    scale, or one raised to 1e-11, would read it TIGHT.
    """
    row = score(sandbox, {'k': SMALL_PY}, {'k': SMALL_ML})
    assert row['verdict'] == 'LOOSE', row
    assert float(row['max_rel_diff']) == pytest.approx(1.877e-16 / 9.97e-12, rel=1e-3), row


def test_identical_still_means_exactly_zero_below_the_floor(sandbox: Path) -> None:
    """Below the floor a key scores its absolute difference, which is zero only for the same dust.

    Different dust scores 1.7e-16, its absolute difference. That is TIGHT, not IDENTICAL, and not
    a value scaled by the floor, which would be 1.7e-04.
    """
    # The same dust on both sides
    same = score(sandbox, {'k': DUST_PY}, {'k': DUST_PY.copy()})
    assert (same['verdict'], same['max_rel_diff']) == ('IDENTICAL', '0.000e+00'), same

    # Different dust on each side
    different = score(sandbox, {'k': DUST_PY}, {'k': DUST_ML})
    assert (different['verdict'], different['max_rel_diff']) == ('TIGHT', '1.700e-16'), different


@pytest.mark.parametrize(
    ('python_side', 'matlab_side'),
    [
        pytest.param([1e-16, 0.0, 0.0], [np.nan, 0.0, 0.0], id='5a-nan-on-the-matlab-side'),
        pytest.param([np.nan, 0.0, 0.0], [1e-16, 0.0, 0.0], id='5b-nan-on-the-python-side'),
    ],
)
def test_a_nan_on_one_side_is_still_a_nan_mismatch_below_the_floor(
    sandbox: Path, python_side: list[float], matlab_side: list[float]
) -> None:
    """A NaN against dust must reach NAN_MISMATCH. Returning 0.0 below the floor would book it IDENTICAL."""
    row = score(sandbox, {'k': np.array(python_side)}, {'k': np.array(matlab_side)})
    assert (row['verdict'], row['worst_key']) == ('NAN_MISMATCH', 'k'), row


def test_nan_on_both_sides_is_agreement_and_the_rest_is_dust(sandbox: Path) -> None:
    """An unassigned value is NaN in both codebases. Masked, it leaves dust that scores 1.7e-16 absolute."""
    row = score(
        sandbox,
        {'k': np.array([np.nan, 8.6e-17, -5.0e-17])},
        {'k': np.array([np.nan, 1.7e-16, 1.2e-16])},
    )
    assert (row['verdict'], row['max_rel_diff']) == ('TIGHT', '1.700e-16'), row


def test_zeros_against_zeros_is_identical_and_divides_by_nothing(sandbox: Path) -> None:
    """Zeros on both sides fall below the floor and score their absolute difference, so nothing is divided by zero."""
    row = score(sandbox, {'k': np.zeros(4)}, {'k': np.zeros(4)})
    assert (row['verdict'], row['max_rel_diff']) == ('IDENTICAL', '0.000e+00'), row


# ------------------------------------------------------------------ the second tool, compare_captures

#: The pairs both tools must band alike: dust, the neighbourhood of the floor, and real digits.
TOOL_PAIRS = [
    pytest.param(DUST_PY, DUST_ML, id='dust-against-dust'),
    pytest.param(np.full(3, 1e-3), DUST_ML, id='1e-3-against-dust'),
    pytest.param(np.full(3, 1e-4), DUST_ML, id='1e-4-against-dust'),
    pytest.param(np.array([5e-13]), np.array([2.5e-13]), id='below-the-floor'),
    pytest.param(np.array([2e-12]), np.array([1e-12]), id='above-the-floor'),
    pytest.param(np.array([1e-12]), np.array([5e-13]), id='at-the-floor'),
    pytest.param(SMALL_PY, SMALL_ML, id='small-with-real-digits'),
    pytest.param(DUST_PY, DUST_PY.copy(), id='the-same-dust'),
    pytest.param(REAL_PY, REAL_ML, id='real-digits'),
]


@pytest.mark.parametrize(('first', 'second'), TOOL_PAIRS)
def test_both_tools_give_the_same_band_and_score(first: np.ndarray, second: np.ndarray) -> None:
    """compare_captures promises compare_corpus's metric, so a band from one means what it means from the other."""
    # Each tool scores the same pair, in the same order
    captures_score = compare_captures.rel_diff(first, second)
    corpus_score = compare_corpus.compare_arrays(first, second)

    # The same band, and the same number behind it
    assert compare_captures.band_of(captures_score) == compare_corpus.band_of(corpus_score)
    assert captures_score == pytest.approx(corpus_score, rel=1e-12, abs=0.0)


def test_compare_captures_applies_the_parity_harness_floor_itself() -> None:
    """Imported, not copied: `from compare_corpus import ROUNDOFF_FLOOR` binds the one object.

    A second literal 1e-12 in compare_captures would score the same today and drift silently the
    day one of the two changed. In CPython a copy is a distinct float object.
    """
    assert compare_captures.ROUNDOFF_FLOOR is compare_corpus.ROUNDOFF_FLOOR


@pytest.mark.parametrize(
    ('new', 'baseline'),
    [
        pytest.param(np.zeros(2), np.array([np.nan, 0.0]), id='a-baseline-nan-against-new-zeros'),
        pytest.param(np.array([np.nan, 0.0]), np.zeros(2), id='a-new-nan-against-baseline-zeros'),
    ],
)
def test_compare_captures_does_not_pass_a_nan_against_zeros_as_identical(new: np.ndarray, baseline: np.ndarray) -> None:
    """A NaN against zeros scores NaN in either order, and no band admits a NaN.

    Returning 0.0 whenever the scale is zero would read a baseline NaN against a new all-zero
    array IDENTICAL, and a change that lost a NaN would pass as inert.
    """
    assert compare_captures.band_of(compare_captures.rel_diff(new, baseline)) == 'DIFFER'
