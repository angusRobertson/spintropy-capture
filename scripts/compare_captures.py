"""
compare_captures.py - diff two directories of spinach_capture .npz files.

Answers one question: did anything change? Used to prove a refactor is inert
on the CPU path, and to check a GPU run against its CPU baseline.

    .venv/bin/python scripts/compare_captures.py BASELINE_DIR NEW_DIR

The metric matches scripts/compare_corpus.py: scale-relative,

    max|a - b| / max(max|a|, max|b|)

which is max-dominated rather than element-wise. An element-wise ratio explodes
wherever the reference is near zero -- for a spectrum, most of it -- and reports
catastrophic disagreement over numerical dust.

Where both arrays are below compare_corpus.ROUNDOFF_FLOOR (1e-12), imported
rather than copied, the absolute difference max|a - b| is scored instead: both
are rounding error there, and a ratio would divide one rounding error by
another.

Bands are the parity harness's own, so a verdict here means the same thing it
means in Validation/parity_comparison.tsv:

    IDENTICAL   exact bits
    TIGHT       <= 1e-12    same computation, different rounding
    CLOSE       <= 1e-6     same answer, accumulated drift
    LOOSE       <= 1e-3     suspicious
    DIFFER      >  1e-3     something is actually different

Exit code is 0 when every array is IDENTICAL, 1 otherwise, so this can gate a
check. Pass --band to accept anything at or tighter than a named band instead.

One key is skipped on both sides: `spintropy_provenance`, the reserved record of
which source file produced a capture. It is text, not an array -- `rel_diff`
cannot subtract it -- and two runs of the same code legitimately differ in it,
because it carries the capture timestamp. Whether a capture still describes its
source is a question `compare_corpus.py captures` answers against the roster;
this tool only asks whether two runs computed the same numbers.

angus.robertson@chem.lu.se
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

# One spelling of the reserved key and of the roundoff floor, shared with the
# parity harness that defines them, rather than second copies that could drift
# from them.
from compare_corpus import PROVENANCE_KEY, ROUNDOFF_FLOOR  # noqa: E402

BANDS = [
    ('IDENTICAL', 0.0),
    ('TIGHT', 1e-12),
    ('CLOSE', 1e-6),
    ('LOOSE', 1e-3),
]


def band_of(diff: float) -> str:
    """Return the verdict band a relative difference falls into."""
    for name, ceiling in BANDS:
        if diff <= ceiling:
            return name
    return 'DIFFER'


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Scale-relative difference between two arrays of the same shape, or the absolute one below ROUNDOFF_FLOOR."""
    if np.array_equal(a, b):
        return 0.0
    scale = max(
        float(np.max(np.abs(a))) if a.size else 0.0,
        float(np.max(np.abs(b))) if b.size else 0.0,
    )
    difference = float(np.max(np.abs(a - b))) if a.size else 0.0

    # Both sides rounding error: score the absolute difference, as compare_corpus.py does
    if scale < ROUNDOFF_FLOOR:
        return difference
    return difference / scale


def main() -> int:
    """Compare two capture directories and report per-array verdicts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('baseline', help='directory of known-good .npz captures')
    ap.add_argument('new', help='directory of .npz captures to check')
    ap.add_argument('--band', default='IDENTICAL', help='worst band to accept (default IDENTICAL)')
    ap.add_argument('--quiet', action='store_true', help='only print the summary and any failures')
    args = ap.parse_args()

    # Refuse a path that is not a directory
    base_dir = pathlib.Path(args.baseline)
    new_dir = pathlib.Path(args.new)
    for d in (base_dir, new_dir):
        if not d.is_dir():
            print(f'not a directory: {d}', file=sys.stderr)
            return 2

    # Refuse an unknown band, and find how far down the bands the accepted ones reach
    accept = [n for n, _ in BANDS] + ['DIFFER']
    if args.band not in accept:
        print(f'unknown band {args.band!r}, expected one of {accept}', file=sys.stderr)
        return 2
    accept_upto = accept.index(args.band)

    # Compare every array of every capture that both directories hold
    worst, worst_where = 0.0, ''
    n_files = n_arrays = n_ok = 0
    problems: list[str] = []
    missing: list[str] = []

    for new_path in sorted(new_dir.glob('*.npz')):
        base_path = base_dir / new_path.name
        if not base_path.exists():
            missing.append(new_path.name)
            continue
        n_files += 1

        with np.load(new_path) as new_npz, np.load(base_path) as base_npz:
            new_keys = set(new_npz.files) - {PROVENANCE_KEY}
            base_keys = set(base_npz.files) - {PROVENANCE_KEY}
            if new_keys != base_keys:
                problems.append(f'KEY_MISMATCH  {new_path.name}  only-in-one: {sorted(new_keys ^ base_keys)}')
                continue

            for key in sorted(new_keys):
                a, b = new_npz[key], base_npz[key]
                n_arrays += 1
                if a.shape != b.shape:
                    problems.append(f'SHAPE_MISMATCH  {new_path.name}:{key}  {a.shape} vs {b.shape}')
                    continue
                diff = rel_diff(a, b)
                verdict = band_of(diff)
                if diff > worst:
                    worst, worst_where = diff, f'{new_path.name}:{key}'
                if accept.index(verdict) <= accept_upto:
                    n_ok += 1
                    if not args.quiet and verdict != 'IDENTICAL':
                        print(f'  {verdict:10s} {diff:.3e}  {new_path.name}:{key}')
                else:
                    problems.append(f'{verdict:10s} {diff:.3e}  {new_path.name}:{key}')

    # Report the summary, then the captures with no baseline and the problems
    print(f'files compared  : {n_files}')
    print(f'arrays compared : {n_arrays}')
    print(f'within {args.band:10s}: {n_ok} / {n_arrays}')
    print(f'worst rel diff  : {worst:.3e}  {worst_where or "(none)"}')

    if missing:
        print(f'\nno baseline for {len(missing)} file(s): {missing[:6]}{" ..." if len(missing) > 6 else ""}')
    if problems:
        print(f'\n{len(problems)} problem(s):')
        for line in problems[:40]:
            print('  ' + line)
        if len(problems) > 40:
            print(f'  ... and {len(problems) - 40} more')
        return 1
    if n_arrays == 0:
        print('\nNOTHING WAS COMPARED - no .npz in the new directory matched a baseline.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
