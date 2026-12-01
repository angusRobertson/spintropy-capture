"""Apples-to-apples comparison of Spintropy against MATLAB Spinach.

Joins these sources into one table, `Validation/parity_comparison.tsv`:

    Validation/python-data/<example>.npz         what the Python example produced
    Validation/matlab-data/<example>.mat         what the MATLAB example produced
    Validation/spintropy_runtimes.tsv            Python timings, peak RSS, GPU
    Validation/matlab_runtimes.tsv               the same for MATLAB
    Validation/corpus/fit_comparables.tsv        the fits compared on their residual
    the expt_file each of those rows names       the experiment each fit is scored against
    Validation/corpus/roster.txt                 each example's MATLAB counterpart
    src/spintropy/examples/<example>             whether each side calls the capture
    Validation/matlab-examples/<counterpart>.m   hook, for the `instrumented` column

The `instrumented` column is read from the working tree when the table is built,
not from the captures, so a rebuild on an edited tree can change it with no run
behind it.

TWO SPEED-UP COLUMNS, AND `compute_speedup` IS THE HONEST ONE
-------------------------------------------------------------
A MATLAB process spends seconds starting and loading Spinach before it
reaches the example, where Python spends a fraction of a second, and it holds
far more memory at that point. On an example that finishes in seconds,
`wall_speedup` is very largely a measurement of interpreter start-up, and
would flatter Python by an order of magnitude.

`compute_speedup` divides the example BODIES, which is the comparison that
says something about the port. `wall_speedup` is kept beside it because it
is what a user actually waits for, and that is a real question too -- just a
different one.

Both, and `memory_ratio`, are booked only when both sides' status is PASS,
and read UNKNOWN otherwise, because a FAIL or TIMEOUT row's times and peak are
not a finished run's. The six columns they divide are copied whatever the
status. See ratio_if_both_passed().

Both captures come from an explicit `capture(...)` call in the example, so the
two sides declare their outputs by name and the comparison never has to guess
which Python variable corresponds to which MATLAB one.

WHY THERE IS NO "BIT IDENTICAL" COLUMN
--------------------------------------
Bit-identical output is not an achievable target and would not be a useful
one. MATLAB and NumPy with SciPy link different BLAS, use different `expm`,
different eigensolvers, and accumulate sums in different orders. Identical
bits would require identical floating-point operation order, which no port can
deliver and none should try to. IDENTICAL is still reported when it happens --
it does, for integer and exactly-representable results -- but the informative
number is HOW CLOSE the two agree, which is why the actual `max_rel_diff` is
carried alongside the band. A port drifting from 1e-14 to 1e-10 is a real
signal that a pass/fail column at any single tolerance would hide.

THE METRIC
----------
Per key, over the whole array:

    max_rel_diff = max|py - ml| / max(max|py|, max|ml|)   when that scale is at least ROUNDOFF_FLOOR
    max_rel_diff = max|py - ml|                           when it is not: both sides are roundoff

Scale-relative, not element-wise relative. An element-wise ratio explodes
wherever the reference is near zero -- which for a spectrum is most of it --
and would report a catastrophic disagreement over numerical dust.

THE SAME FAILURE ONE LEVEL UP, AND THE FLOOR THAT ENDS IT
---------------------------------------------------------
A scale-relative ratio still explodes when the WHOLE array is roundoff on both
sides, because it then divides one rounding error by another. The population
of a level the dynamics never reaches is such an output: both languages return
about 1e-16 there, and the ratio of the two is a DIFFER made of noise.

So where both sides are below ROUNDOFF_FLOOR, a key scores its ABSOLUTE
difference. That keeps IDENTICAL meaning exactly zero, passes a NaN on either
side through to NAN_MISMATCH, and cannot read worse than CLOSE.
`scripts/compare_captures.py` imports the same constant and applies the same
floor. The two tools still differ where `compare_captures.rel_diff` neither masks
a NaN both sides share nor casts integer and boolean arrays.

One absolute constant is safe only while no declared output that carries real
digits is that small. The floor is in each output's own units, and an output in
SI units can be legitimately tiny. Measured over every captured key, 557 keys
of 287 examples: two keys are below 1e-12, both structural zeros. They are
`quantum_tech/jaynes_cummings_b`'s `pop_3`, the population of a cavity level
its dynamics never reaches, and `shaped_pulses/shaped_pulse_slr`'s `Cy`
(Python side only; the imaginary part of an SLR waveform whose recursion is
real, 2.4e-17 of `Cx`). The nearest keys above the floor are
`esr_sol_pulsed/ridme_cu_nitroxide`'s imaginary trace at 9.97e-12, where the
sides agree to 1.9e-16, and `relaxation_theory/nz_vs_redfield_1`'s `tau_grid`,
correlation times of 2.5e-12 to 2e-11 s (Python side only). The floor changes
one verdict, `jaynes_cummings_b`'s. List the sub-floor keys again before a
build is kept. A key below the floor that is not a structural zero carries
real digits the floor would score as roundoff, so the constant has to be
reconsidered before such a build is trusted.

A CAPTURE FILENAME IS NOT PROOF THAT AN EXAMPLE EXISTS
------------------------------------------------------
Captures are stored flat -- `dnp_liq__ccdnp__rates_main_text.npz` -- and the
name is the roster path with '/' replaced by '__'. Decoding a capture filename
back through that substitution does not give an example: a capture whose
example has since been renamed decodes into one that does not exist. So the
example set is never the roster UNIONED with the decoded capture filenames.

That is not a cosmetic fault. When examples move and nothing renames their
captures, a union produces the same science TWICE: one row under the dead name
carrying the verdict, one under the live roster name reading
`MISSING(python+matlab)`.

So the roster -- through the two runtime tables -- is the ONLY authority on what
an example is. A capture that names no roster example is an ORPHAN, reported and
counted, never a row. `captures` exits 1 when any exist. IT IS NOT A PRE-COMMIT
GATE, deliberately: it also exits 1 on a STALE capture, and any byte change to
an example makes its capture STALE, so as a gate on a commit it would fail on
the age of a capture rather than on the commit. It is a pre-parity audit: run it
before every `build`, so that a build which is kept compares two sides captured
by one generation of the code. A count in a log is no gate either: orphans
that a build only counts stay until someone moves them out of the capture
directories.

WHAT A CAPTURE RECORDS ABOUT ITS OWN SOURCE
-------------------------------------------
Both capture writers reserve one key, `spintropy_provenance`, holding a small
key=value text block that names the source file which was executing and the
sha256 of its bytes. It is metadata, not science, so `load_npz` and `load_mat`
lift it out of the comparison and hand it back separately -- left among the
arrays it would report as a key one side has and the other does not, and
`compare_arrays` would try to `astype(np.float64)` a string.

`captures` re-reads that one key on its own, without decompressing any arrays,
and asks whether the hash still matches the source the capture's FILENAME
implies -- the roster path, joined through `Validation/corpus/roster.txt` onto
each side's source tree. `capture_staleness` carries why the filename is the
join, why the recorded path is not, and why the join needs the roster rather
than a suffix swap.

A FILE THAT WILL NOT OPEN IS NOT A STALENESS FACT
-------------------------------------------------
`spinach_capture.m` rewrites the whole `.mat` on EVERY call -- MATLAB has no
`atexit` -- and every MATLAB example runs under `run_capped.py`, which enforces
a timeout and an RSS ceiling by killing the process group. A kill landing
inside `save -v7.3` leaves a partial HDF5 file that the ledger books TIMEOUT
and leaves on disk. A corrupt capture is therefore ROUTINE here rather than
exceptional -- an interrupted run can leave a 0-byte `.npz` or a truncated one
that raises `BadZipFile` -- so every read of one is guarded per FILE and a failure is
reported against the file that caused it: `unreadable` in `captures`, an
`UNREADABLE(side)` verdict in `build`.

NEITHER GATES. A file nobody can read says nothing either way about whether
some other capture is stale, so gating a staleness audit on it would block it
on something it is not about. It is still counted and NAMED, because a capture
nobody can read is worse than one that merely says nothing, and because the
exception text does not always identify it -- a truncated `.npz` raises a bare
`BadZipFile: File is not a zip file`.

THE SOURCE IS GUARDED THE SAME WAY. A staleness verdict opens TWO files, and the
second -- the `.py` or `.m` being hashed -- fails for its own reasons: a path
that is a directory, a mode-000 file, any `OSError` on open. Unguarded, one
such source aborts the whole audit before it prints anything: no bucket
counts, no file named, exit code lost. It books the same `unreadable` entry,
naming the source as well as the capture. See `sha256_of_guarded`.

    .venv/bin/python scripts/compare_corpus.py build      # write the table, and beside it the date it was built
    .venv/bin/python scripts/compare_corpus.py report     # summarise it
    .venv/bin/python scripts/compare_corpus.py captures   # audit, exit 1 on orphans or STALE
"""

from __future__ import annotations

import datetime
import hashlib
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from corpus import read_roster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / 'Validation'
PY_DATA = VALIDATION / 'python-data'
ML_DATA = VALIDATION / 'matlab-data'
PY_RUNTIMES = VALIDATION / 'spintropy_runtimes.tsv'
ML_RUNTIMES = VALIDATION / 'matlab_runtimes.tsv'
TABLE = VALIDATION / 'parity_comparison.tsv'
FIT_COMPARABLES = VALIDATION / 'corpus' / 'fit_comparables.tsv'
# The corpus definition, and the only authority on which `.m` an example pairs
# with. Named here rather than taken from `corpus.ROSTER` so a test can point the
# audit at a roster of its own; `read_roster` already takes a path.
ROSTER = VALIDATION / 'corpus' / 'roster.txt'
# The instrumented copies, NOT Spinach-main-live: these are what the MATLAB
# runner actually executes, so they are what a .mat capture is a claim about.
MATLAB_EXAMPLES = VALIDATION / 'matlab-examples'

HEADER = [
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
    'instrumented',
]
UNKNOWN = '-'

# Reserved on both sides: the one key in a capture that no example declares.
# Spelled here exactly as the two writers spell it -- src/spintropy/kernel/
# utilities/spinach_capture.py and scripts/matlab_benchmarks/spinach_capture.m.
PROVENANCE_KEY = 'spintropy_provenance'

# Agreement bands, tightest first. The boundaries are round numbers chosen to
# separate "same computation, different rounding" (TIGHT) from "same answer,
# accumulated drift" (CLOSE) from "something is actually different" (LOOSE).
BANDS = (
    ('TIGHT', 1e-12),
    ('CLOSE', 1e-6),
    ('LOOSE', 1e-3),
)

# Below this on both sides an output is rounding error: see THE METRIC above
ROUNDOFF_FLOOR = 1e-12

# The dtype of each class spinach_capture.m admits, numeric or logical, by the
# name a -v7.3 dataset's `MATLAB_class` gives it: an empty array keeps its class
MATLAB_CLASS_DTYPES = {
    'double': np.float64,
    'single': np.float32,
    'int8': np.int8,
    'uint8': np.uint8,
    'int16': np.int16,
    'uint16': np.uint16,
    'int32': np.int32,
    'uint32': np.uint32,
    'int64': np.int64,
    'uint64': np.uint64,
    'logical': np.bool_,
}


def band_of(diff: float) -> str:
    """Name the agreement band a scale-relative difference falls in."""
    if diff == 0.0:
        return 'IDENTICAL'
    for name, ceiling in BANDS:
        if diff <= ceiling:
            return name
    return 'DIFFER'


def decode_provenance(raw: object) -> str:
    """Decode the reserved provenance block, whichever writer produced it.

    The two writers put the same text through different type systems and both
    arrive here as an array. `np.savez_compressed` stores Python's `str` as a
    0-d `<U` array; MATLAB's char row vector saved `-v7.3` reaches h5py as
    uint16 code points, in an (n, 1) dataset that `load_mat` may already have
    transposed. Everything is therefore ravelled before it is read, and the
    dtype -- not the shape -- decides how.
    """
    array = np.asarray(raw)
    flat = array.ravel()
    if array.dtype.kind in 'iu':
        return ''.join(chr(int(code)) for code in flat)
    if array.dtype.kind in 'US':
        if flat.size == 0:
            return ''
        if flat.size != 1:
            raise TypeError(f'{PROVENANCE_KEY}: expected one text block, got {array.shape} of {array.dtype}')
        value = flat[0]
        return value.decode('utf-8') if isinstance(value, bytes) else str(value)
    raise TypeError(f'{PROVENANCE_KEY}: cannot read a {array.dtype} array as text')


def parse_provenance(block: str | None) -> dict[str, str]:
    """Split a provenance block into its fields; {} when there is no block.

    Split on the FIRST '=' only. A value carries arbitrary punctuation of its
    own -- `source_sha256=unavailable:unreadable-PermissionError` is one the
    Python writer emits -- and only the key is constrained. A line with no '='
    at all is not a field and is passed over.
    """
    fields: dict[str, str] = {}
    for line in (block or '').splitlines():
        key, separator, value = line.partition('=')
        if separator:
            fields[key.strip()] = value.strip()
    return fields


def sha256_of(path: Path) -> str:
    """Lowercase hex sha256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def under_root(path: Path) -> str:
    """`path` written relative to the repo root, or in full when it is not under it.

    The fallback is not decoration. This is called only from the guarded arm of
    `capture_staleness`, whose whole point is that one bad file costs one verdict
    and no other; a bare `relative_to` would raise `ValueError` on a source a
    caller had repointed outside `ROOT`, trading the crash class straight back
    for itself one line after it was closed.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_provenance(path: Path) -> str | None:
    """One capture's provenance block, or None if it carries none.

    Reads that key ALONE, and that is the point of the function rather than an
    optimisation: the captures run to gigabytes, and one capture to hundreds of
    megabytes, so an audit that walked them all through `load_npz`/`load_mat`
    would decompress every array to read four lines. Both formats serve one
    member on demand -- `np.load` decompresses a zip entry when it is indexed,
    h5py reads one dataset -- so the audit costs the directory listing and
    little else.
    """
    if path.suffix == '.npz':
        with np.load(path) as handle:
            if PROVENANCE_KEY not in handle.files:
                return None
            return decode_provenance(handle[PROVENANCE_KEY])
    if path.suffix == '.mat':
        import h5py

        with h5py.File(path, 'r') as handle:
            if PROVENANCE_KEY not in handle:
                return None
            return decode_provenance(np.array(handle[PROVENANCE_KEY]))
    raise ValueError(f'read_provenance: not a capture file: {path}')


def why_unreadable(err: BaseException) -> str:
    """Name an exception in one line, safe to put in a TSV field.

    Whitespace is collapsed because this text is written into `worst_key` in
    `parity_comparison.tsv`, where a newline would end the row early and a tab
    would invent a column. h5py's messages are the ones that need it.
    """
    return ' '.join(f'{type(err).__name__}: {err}'.split())


def read_provenance_guarded(path: Path) -> tuple[str | None, str | None]:
    """`read_provenance`, but a capture that will not open names itself.

    Returns `(block, None)` when the file opened -- `block` is None when the
    capture simply carries no such key, which is not a failure -- and
    `(None, reason)` when it did not.

    THE NET IS WIDE ON PURPOSE, AND IT IS NOT SILENT. Five corruption modes
    raise five different types: a float64
    provenance value gives `TypeError`, a truncated `.mat` `OSError`, a truncated
    `.npz` `zipfile.BadZipFile`, a 0-byte `.npz` `EOFError`, a 0-byte `.mat`
    `OSError`. There is no bounded tuple to catch, because the input is an
    arbitrarily damaged binary file. What makes a wide net safe rather than a
    swallow is that every catch is REPORTED, against the path that caused it and
    carrying the exception type -- so a defect in `decode_provenance` itself
    would surface as hundreds of identical `TypeError` lines rather than vanish.
    """
    try:
        return read_provenance(path), None
    except Exception as err:
        return None, why_unreadable(err)


def sha256_of_guarded(path: Path) -> tuple[str | None, str | None]:
    """`sha256_of`, but a source file that will not read names itself.

    Returns `(digest, None)` when the file read and `(None, reason)` when it did
    not. This is `read_provenance_guarded`'s pair on the other side of the
    comparison: `capture_staleness` opens TWO files per verdict, and with only
    the capture guarded, an unreadable SOURCE brings back the failure the
    capture-side guard ends. Unguarded, a Python source that is a DIRECTORY
    stops the audit with `IsADirectoryError`, and a mode-000 one with
    `PermissionError`, before it prints a bucket count, names a file or returns
    an exit code.

    THE NET IS NARROWER THAN THE CAPTURE SIDE'S, ON PURPOSE. `read_provenance`
    parses an arbitrarily damaged binary and has five measured failure types, so
    there is no bounded tuple to catch there. `sha256_of` does an `open`, a
    sequence of reads and a hash, and every way those fail is an `OSError`.
    Catching `Exception` here would be a swallow rather than a net.
    """
    try:
        return sha256_of(path), None
    except OSError as err:
        return None, why_unreadable(err)


def load_npz(path: Path) -> tuple[dict[str, np.ndarray], str | None]:
    """The captured arrays, and the reserved provenance block beside them.

    The block is returned rather than discarded, and kept out of the arrays
    rather than left among them: it is a claim about which source produced the
    capture, not one of the outputs the example declared.
    """
    with np.load(path) as handle:
        arrays = {key: handle[key] for key in handle.files if key != PROVENANCE_KEY}
        block = decode_provenance(handle[PROVENANCE_KEY]) if PROVENANCE_KEY in handle.files else None
    return arrays, block


def empty_of(key: str, size: np.ndarray, matlab_class: object) -> np.ndarray:
    """The empty array that a -v7.3 dataset carrying `MATLAB_empty` stands for.

    MATLAB writes no elements for an empty array. The dataset holds the array's
    size instead, as uint64, with the attributes `MATLAB_class` and
    `MATLAB_empty` (1), and the size is in MATLAB's own order, where the axes
    of a non-empty dataset come back reversed. Measured with R2025b, through
    `save -v7.3` and through spinach_capture.m: `zeros(0,3)` stores [0 3],
    `zeros(3,0)` [3 0] and `zeros(2,0,4)` [2 0 4], and MATLAB loads each back
    at that size. A complex empty is stored as a real one, and MATLAB loads it
    back real.

    Read as data, the size is a wrong array: a 0x0 output captured on both
    sides would set Python's (0, 0) array against the (2,) array of its size,
    and book SHAPE_MISMATCH.

    An empty array of a class a capture cannot hold, or a size with no zero
    extent, raises rather than invent elements; `compare_example` books it
    UNREADABLE(matlab).
    """
    name = matlab_class.decode() if isinstance(matlab_class, bytes) else str(matlab_class)
    if name not in MATLAB_CLASS_DTYPES:
        raise ValueError(f'{key}: an empty array of MATLAB class {name!r}, which a capture cannot hold')
    shape = tuple(int(extent) for extent in np.ravel(size))
    if 0 not in shape:
        raise ValueError(f'{key}: MATLAB_empty is set, but the recorded size {shape} has no zero extent')
    return np.empty(shape, dtype=MATLAB_CLASS_DTYPES[name])


def load_mat(path: Path) -> tuple[dict[str, np.ndarray], str | None]:
    """Read a -v7.3 (HDF5) .mat written by spinach_capture.m.

    Four MATLAB conventions have to be undone here:

    * HDF5 stores the transpose of MATLAB's column-major layout, so every
      dataset comes back with its axes reversed and must be transposed.
    * MATLAB has no native complex type in HDF5; spinach_capture.m's complex
      arrays arrive as a compound dtype with 'real' and 'imag' fields.
    * a char array arrives as uint16 code points. The reserved provenance key
      is the only char field a capture holds, so it is decoded and returned
      separately instead of being transposed into the comparison.
    * an empty array arrives as its size, under the attribute `MATLAB_empty`,
      and is rebuilt at that size and class. See empty_of().
    """
    import h5py

    out: dict[str, np.ndarray] = {}
    block: str | None = None
    with h5py.File(path, 'r') as handle:
        for key in handle:
            # HDF5 bookkeeping, e.g. #refs#
            if key.startswith('#'):
                continue
            dataset = handle[key]
            raw = np.array(dataset)
            if key == PROVENANCE_KEY:
                block = decode_provenance(raw)
                continue
            # An empty array's dataset holds its size, not its elements
            if dataset.attrs.get('MATLAB_empty', 0):
                out[key] = empty_of(key, raw, dataset.attrs.get('MATLAB_class'))
                continue
            if raw.dtype.names and 'real' in raw.dtype.names:
                raw = raw['real'] + 1j * raw['imag']
            out[key] = raw.T
    return out, block


def align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Reconcile the two shape conventions, or None if genuinely different.

    MATLAB has no 1-D array: a vector is n x 1 or 1 x n, and a scalar is
    1 x 1. Python's counterparts are (n,) and (). Squeezing both removes that
    purely representational difference without hiding a real one, because a
    squeeze cannot make two different element counts agree.
    """
    a, b = np.squeeze(a), np.squeeze(b)
    if a.shape != b.shape:
        return None
    return a, b


def compare_arrays(a: np.ndarray, b: np.ndarray) -> float:
    """Scale-relative max difference between two aligned arrays, or the absolute one below ROUNDOFF_FLOOR."""
    a = a.astype(np.complex128) if np.iscomplexobj(a) or np.iscomplexobj(b) else a.astype(np.float64)
    b = b.astype(a.dtype)

    # NaN in the same place on both sides is agreement, not disagreement --
    # an unassigned coupling is legitimately NaN in both codebases.
    both_nan = np.isnan(a) & np.isnan(b)
    if both_nan.any():
        a = np.where(both_nan, 0, a)
        b = np.where(both_nan, 0, b)

    # The larger magnitude of the two sides, and their largest disagreement
    scale = max(float(np.max(np.abs(a))) if a.size else 0.0, float(np.max(np.abs(b))) if b.size else 0.0)
    difference = float(np.max(np.abs(a - b))) if a.size else 0.0

    # Both sides rounding error: a ratio would divide one rounding error by another
    if scale < ROUNDOFF_FLOOR:
        return difference
    return difference / scale


def fit_residual(py: dict, ml: dict, spec: dict[str, str]) -> tuple[str, np.ndarray, np.ndarray]:
    """RMSD of each side's prediction against the experiment both were fitting.

    A least-squares example's captured output is the FITTED PARAMETER, so
    comparing it asks whether two different optimisers stopped in the same
    place -- which is not a question about the port. The two forward models
    can agree to rounding on the same parameters while the fitted parameters
    themselves differ.

    The comparable is how well each fit the DATA. Both sides minimised
    against the same experimental file, so the residual is defined for each
    independently and the two are directly comparable even when the
    parameters are not. Lower is the better fit.

    Returned as one-element arrays so the caller runs them through
    `compare_arrays` like any other key -- the metric must not fork.
    """
    path = ROOT / spec['expt_file']
    if not path.exists():
        raise SystemExit(f'fit_comparables: no such experiment file: {spec["expt_file"]}')
    raw = sio.loadmat(path)
    if spec['expt_var'] not in raw:
        raise SystemExit(f'fit_comparables: {spec["expt_file"]} has no variable {spec["expt_var"]}')
    expt = np.asarray(raw[spec['expt_var']]).ravel()

    key = spec['pred_key']
    out = []
    for side, cap in (('python', py), ('matlab', ml)):
        pred = np.asarray(cap[key]).ravel()
        if pred.shape != expt.shape:
            raise SystemExit(
                f'fit_comparables: {side} {key} is {pred.shape}, experiment is {expt.shape} -- '
                'the declaration names the wrong variable, or the example changed'
            )
        out.append(np.array([float(np.sqrt(np.mean((pred - expt) ** 2)))]))
    return f'rmsd({key})', out[0], out[1]


def compare_example(py_path: Path, ml_path: Path, fit: dict[str, str] | None = None) -> dict[str, str]:
    """Compare one example's two captures, or say which of the two would not open.

    The provenance block is dropped here on purpose: whether a capture still
    describes its source is `captures`' question, not this one's, and it is
    answered without reading the arrays at all. See read_provenance().

    The two loads are guarded SEPARATELY, so the row can say which side failed,
    and guarded HERE rather than around the comparison, so that a defect in
    `align` or `compare_arrays` still raises instead of being booked as a
    corrupt file. `build` walks every capture, and one partial HDF5 file must
    not cost all the others their verdicts. See read_provenance_guarded() for
    why the net is this wide.
    """
    loaded: dict[str, dict[str, np.ndarray]] = {}
    unreadable: dict[str, str] = {}
    for side, path, load in (('python', py_path, load_npz), ('matlab', ml_path, load_mat)):
        try:
            loaded[side], _ = load(path)
        except Exception as err:
            unreadable[side] = why_unreadable(err)
    if unreadable:
        return {
            'verdict': f'UNREADABLE({"+".join(unreadable)})',
            'max_rel_diff': UNKNOWN,
            'worst_key': '; '.join(f'{side}: {reason}' for side, reason in unreadable.items()),
            'keys_compared': UNKNOWN,
            'keys_python_only': UNKNOWN,
            'keys_matlab_only': UNKNOWN,
        }

    py, ml = loaded['python'], loaded['matlab']
    shared = sorted(set(py) & set(ml))
    py_only = sorted(set(py) - set(ml))
    ml_only = sorted(set(ml) - set(py))

    # A declared fit example swaps its fitted parameters for the residual.
    # The parameters stay CAPTURED -- they are the diagnostic you want when a
    # fit does move -- they simply stop deciding the verdict.
    if fit is not None and fit['pred_key'] in py and fit['pred_key'] in ml:
        name, rp, rm = fit_residual(py, ml, fit)
        dropped = {k for k in fit['drop_keys'].split(',') if k}
        shared = [k for k in shared if k not in dropped]
        py, ml = dict(py), dict(ml)
        py[name], ml[name] = rp, rm
        shared.append(name)

    if not shared:
        return {
            'verdict': 'KEY_MISMATCH',
            'max_rel_diff': UNKNOWN,
            'worst_key': UNKNOWN,
            'keys_compared': '0',
            'keys_python_only': ','.join(py_only) or UNKNOWN,
            'keys_matlab_only': ','.join(ml_only) or UNKNOWN,
        }

    worst, worst_key, shape_bad, nan_bad = -1.0, UNKNOWN, [], []
    for key in shared:
        aligned = align(py[key], ml[key])
        if aligned is None:
            shape_bad.append(f'{key}{np.squeeze(py[key]).shape}vs{np.squeeze(ml[key]).shape}')
            continue
        diff = compare_arrays(*aligned)
        # A NaN on one side only makes the difference NaN, and every comparison
        # against NaN is False -- so `diff > worst` would silently drop it and
        # an example disagreeing ONLY that way would read IDENTICAL.
        if np.isnan(diff):
            nan_bad.append(key)
            continue
        if diff > worst:
            worst, worst_key = diff, key

    if shape_bad:
        verdict = 'SHAPE_MISMATCH'
        worst_key = ';'.join(shape_bad)
    elif nan_bad:
        verdict = 'NAN_MISMATCH'
        worst_key = ';'.join(nan_bad)
    else:
        verdict = band_of(worst)

    return {
        'verdict': verdict,
        'max_rel_diff': f'{worst:.3e}' if worst >= 0 else UNKNOWN,
        'worst_key': worst_key,
        'keys_compared': str(len(shared) - len(shape_bad)),
        'keys_python_only': ','.join(py_only) or UNKNOWN,
        'keys_matlab_only': ','.join(ml_only) or UNKNOWN,
    }


def read_fit_comparables() -> dict[str, dict[str, str]]:
    """Examples whose captured output is a FITTED PARAMETER, not a result.

    Declared in a table rather than branched on in code, because this is a
    category and not a special case: any least-squares example has it, and a
    new one must be declarable without editing the comparison.
    """
    rows: dict[str, dict[str, str]] = {}
    if not FIT_COMPARABLES.exists():
        return rows
    lines = FIT_COMPARABLES.read_text(encoding='utf-8').splitlines()
    header = lines[0].split('\t')
    for line in lines[1:]:
        if not line.strip():
            continue
        fields = line.split('\t')
        if len(fields) != len(header):
            raise SystemExit(f'fit_comparables: malformed row: {line!r}')
        rows[fields[0]] = dict(zip(header, fields))
    return rows


def read_runtimes(path: Path) -> dict[str, dict[str, str]]:
    """The rows of a tab-separated table keyed by their first field, skipping any of the wrong width; {} when absent."""
    rows: dict[str, dict[str, str]] = {}
    if not path.exists():
        return rows
    lines = path.read_text().splitlines()
    if not lines:
        return rows
    header = lines[0].split('\t')
    for line in lines[1:]:
        fields = line.split('\t')
        if len(fields) == len(header):
            rows[fields[0]] = dict(zip(header, fields))
    return rows


def ratio(numerator: str, denominator: str) -> str:
    """denominator / numerator, so >1 means Python wins. UNKNOWN if either is."""
    try:
        num, den = float(numerator), float(denominator)
    except ValueError:
        return UNKNOWN
    if num <= 0:
        return UNKNOWN
    return f'{den / num:.2f}'


def ratio_if_both_passed(python_row: dict[str, str], matlab_row: dict[str, str], column: str) -> str:
    """`ratio` of one runtime column, booked only when both sides' status is PASS.

    A FAIL or TIMEOUT row still holds times and a peak, but not a finished
    run's: the run broke off or was stopped, so its peak is at most a lower
    bound and its times measure no complete run. Booked whatever the status,
    the ratios mislead.
    """
    if python_row.get('status') != 'PASS' or matlab_row.get('status') != 'PASS':
        return UNKNOWN
    return ratio(python_row.get(column, UNKNOWN), matlab_row.get(column, UNKNOWN))


def calls_capture(path: Path) -> bool:
    """Whether a source file exists and carries a `spinach_capture` call at all.

    An example whose `.py` or whose instrumented `.m` has no call leaves no
    capture on that side, so its MISSING row says nothing about whether it ran.
    A path that is absent, or is not a file, reads False. A file that exists
    but will not read raises OSError, which `build` catches and names. `build`
    reads the MATLAB copy only after a `.py` that calls the hook, so an
    unreadable copy behind a bare `.py` reads 'no' without being named.
    """

    return path.is_file() and 'spinach_capture(' in path.read_text(encoding='utf-8', errors='replace')


def capture_orphans(examples: list[str]) -> dict[str, list[str]]:
    """Capture files that name no example in `examples`, by side.

    Keyed by side ('python' / 'matlab') so a caller can say which directory to
    look in. The check is on the NAME only: an orphan's contents may be perfectly
    good, and usually are -- what is broken is that nothing can find them.
    """
    live = {e[: -len('.py')].replace('/', '__') for e in examples}
    return {
        'python': sorted(p.stem for p in PY_DATA.glob('*.npz') if p.stem not in live),
        'matlab': sorted(p.stem for p in ML_DATA.glob('*.mat') if p.stem not in live),
    }


class Staleness(NamedTuple):
    """One side's captures, sorted by what they say about their own source.

    `stale` carries (stem, recorded digest, current digest) because a gate has
    to show its working. `unreadable` and `unresolved` carry (stem, reason)
    because neither is a fact about a hash and the reason IS the content -- an
    operator cannot act on either without it. An `unreadable` reason also names
    WHICH file would not read, because the stem names only the capture and the
    failure may have been the source it is checked against. The other three carry
    stems, because a count is all any of them is.
    """

    current: list[str]
    stale: list[tuple[str, str, str]]
    unrecorded: list[str]
    unverifiable: list[str]
    unreadable: list[tuple[str, str]]
    unresolved: list[tuple[str, str]]


def capture_staleness(examples: list[str]) -> dict[str, Staleness]:
    """Whether each capture still describes the source that produced it, by side.

    A capture is a claim about a source, and the claim expires when the source
    changes. A capture of an older instrumented `.m` beside a fresh Python
    capture can book a confident `DIFFER` though neither side computed anything
    wrong: they are two different generations, and nothing on disk says so.

    THE `.m` IS RESOLVED THROUGH THE ROSTER, NOT BY A SUFFIX SWAP
    -------------------------------------------------------------
    The Python source is the roster's FIRST column and needs no lookup. The
    MATLAB one is its SECOND column, and the two are different things: when the
    examples move to a new layout and the reference tree does not, a list that
    assumes one path can name both files points at nothing.

    Resolving the `.m` as `example[:-3] + '.m'` under
    `Validation/matlab-examples/` is that assumption again.
    `instrument_matlab` WRITES each copy at the second column, so a swap on the
    first would look for the divergent ones in directories nothing writes to and
    book every one of them `unverifiable`, on whatever day the columns part.
    `verify()` in instrument_examples.py joins through the roster; this joins
    the same way, from the same file, so a rename moves both at once.

    An example the roster does not name at all loses its `.m` AND NOTHING ELSE,
    and `unresolved` is a ONE-SIDED bucket for exactly that reason. The Python
    source is derived as `ROOT/src/spintropy/examples/<example>` straight from
    the runtime-table key and never consults the roster, so it cannot land there
    by construction: that side is still graded, and can still GATE. Only the
    MATLAB side books `unresolved`, and does so rather than being skipped. So
    an off-roster example is not unjudged on both sides: it is gated on one.

    The bucket is reachable. The example list comes from the two RUNTIME tables,
    which outlive a roster edit, so an example whose port is retired can stay in
    them after its roster row is gone.

    THE HASH IS THE CHECK; THE RECORDED PATH IS ONLY A DIAGNOSTIC
    ------------------------------------------------------------
    The join is on the CAPTURE FILENAME -- the roster path with '/' replaced by
    '__' -- which already names the source. It is deliberately NOT on the
    `source_path` the capture records, because a MATLAB example is not executed
    from the tracked copy: each MATLAB run stages a template of the examples
    tree with the instrumented copies laid over it (`instrument_examples.py
    stage`), and runs every example from a working root of its own made from it
    (`instrument_examples.py workdir`), under the job's scratch inside a job.
    The recorded path names that working root -- absolute inside a job, where
    no pyproject.toml lies above the job's scratch, and repository-relative
    under tmp/ outside one -- and the root is removed with the example. Same
    bytes, different path. A check that compared the recorded path against the
    tracked one would fire on every single MATLAB capture while telling you
    nothing about any of them.

    WHY THE HASH, AND WHY AN MTIME COMPARISON MUST NOT COME BACK
    ------------------------------------------------------------
    The weak alternative compares MTIMES: a capture older than its source is
    called stale. A project-wide rename rewrites the mtime of essentially
    every source without changing a line of behaviour, so mtime cannot separate
    "the source moved on" from "the tree was renamed around it", and such a
    check fires on nearly every row. A check that fires on nearly every row is
    not a check; it teaches its reader to skip the line.

    The hash is the strong version: each writer records the sha256 of the
    source it was executing, so the claim travels inside the artefact instead
    of being inferred from the filesystem around it. A rename costs nothing and
    an edit is caught -- the pair of properties mtime could not have at once.

    SIX ENTRIES, AND EXACTLY ONE OF THEM IS A GATE
    ----------------------------------------------
    current       recorded hash == sha256 of the source. Silent.
    stale         recorded hash != it. THE GATE: `captures` exits 1.
    unrecorded    no `spintropy_provenance` key, or `source_sha256=unavailable:`.
                  A COUNT ONLY, NEVER A GATE. Every capture written before
                  the key existed is unrecorded, so gating on it would fail
                  every such capture, which is the mtime mistake again under
                  a better mechanism.
    unverifiable  a capture that records a hash whose source no longer RESOLVES.
                  Usually gone; `Path.exists()` is also False for a symlink loop
                  (ELOOP), so this bucket means unreachable, not absent.
                  Counted rather than dropped, because nothing else reports it:
                  `capture_orphans` asks the mirror question, whether a capture
                  names a roster example at all. STRONGER than unrecorded -- a
                  stored verdict about code that is gone beats no verdict -- so
                  it is on the summary line.
    unreadable    the capture would not open, its provenance value is not text,
                  or the SOURCE it would be checked against will not read. NOT A
                  GATE; the module docstring carries why, and why it is named
                  rather than merely counted. See sha256_of_guarded() for the
                  source's side.
    unresolved    no roster row names the example, so no `.m` path can be
                  derived for it. Named, not skipped: a silent skip hides part
                  of the corpus from a run that claims to cover it. Not a gate --
                  nothing has been measured to say what a healthy count is, and
                  inventing a threshold would be a guess.

    Only `source_sha256` is read. `schema` is recorded by both writers and is
    not branched on here, because there is one schema and inventing a policy for
    a second would be a guess.
    """
    counterparts = {row.py: row.m_file for row in read_roster(ROSTER)}
    out = {side: Staleness([], [], [], [], [], []) for side in ('python', 'matlab')}
    for example in examples:
        stem = example[: -len('.py')].replace('/', '__')
        counterpart = counterparts.get(example)
        for side, cap, src in (
            ('python', PY_DATA / f'{stem}.npz', ROOT / 'src' / 'spintropy' / 'examples' / example),
            ('matlab', ML_DATA / f'{stem}.mat', (MATLAB_EXAMPLES / counterpart) if counterpart is not None else None),
        ):
            if not cap.exists():
                continue
            verdicts = out[side]
            if src is None:
                verdicts.unresolved.append((stem, f'no roster row names {example}, so no .m path can be derived'))
                continue
            block, failure = read_provenance_guarded(cap)
            if failure is not None:
                verdicts.unreadable.append((stem, failure))
                continue
            recorded = parse_provenance(block).get('source_sha256', '').lower()
            if not recorded or recorded.startswith('unavailable'):
                verdicts.unrecorded.append(stem)
            elif not src.exists():
                verdicts.unverifiable.append(stem)
            else:
                # Branch on the DIGEST, not on the reason: the two are exactly
                # complementary, and only this form narrows `current` to `str`.
                current, failure = sha256_of_guarded(src)
                if current is None:
                    verdicts.unreadable.append((stem, f'source {under_root(src)} would not read -- {failure}'))
                elif recorded == current:
                    verdicts.current.append(stem)
                else:
                    verdicts.stale.append((stem, recorded, current))
    return out


def captures() -> int:
    """Audit the capture directories. Exit 1 on any orphan and on any STALE capture."""
    py_rt = read_runtimes(PY_RUNTIMES)
    ml_rt = read_runtimes(ML_RUNTIMES)
    examples = sorted(set(py_rt) | set(ml_rt))
    orphans = capture_orphans(examples)
    n_orphans = sum(len(v) for v in orphans.values())

    freshness = capture_staleness(examples)
    n_current = sum(len(f.current) for f in freshness.values())
    n_stale = sum(len(f.stale) for f in freshness.values())
    n_unrecorded = sum(len(f.unrecorded) for f in freshness.values())
    n_unverifiable = sum(len(f.unverifiable) for f in freshness.values())
    n_unreadable = sum(len(f.unreadable) for f in freshness.values())
    n_unresolved = sum(len(f.unresolved) for f in freshness.values())

    # EVERY bucket, on the one line a reader skims. `unverifiable` and
    # `unreadable` are stronger warnings than `unrecorded`: a capture
    # recording a real hash whose source has VANISHED is a stored verdict
    # about code that is gone, and one that will not open at all says even
    # less than a capture that says nothing.
    print(
        f'source hash: {n_current} current, {n_stale} STALE, {n_unrecorded} unrecorded, '
        f'{n_unverifiable} unverifiable, {n_unreadable} unreadable, {n_unresolved} unresolved'
    )
    if n_unrecorded:
        # A COUNT, never a gate. See capture_staleness().
        print(
            f'    {n_unrecorded} capture(s) record no usable source hash. That is not a\n'
            '    failure: a capture written before the spintropy_provenance key existed\n'
            '    cannot say which generation it came from, and re-running it records one.'
        )
    if n_unverifiable:
        print(
            f'    {n_unverifiable} capture(s) record a hash whose source does not resolve '
            '(gone, or an unreachable symlink) -- nothing to check against'
        )
    # Named, not just counted: neither an exception message nor a missing roster
    # row identifies the file it happened to, and an operator who has to bisect
    # every capture to find one is being handed a worse audit than no audit.
    for label, entries in (
        ('UNREADABLE', [(side, *e) for side, v in freshness.items() for e in v.unreadable]),
        ('UNRESOLVED', [(side, *e) for side, v in freshness.items() for e in v.unresolved]),
    ):
        for side, stem, reason in entries[:10]:
            held = PY_DATA if side == 'python' else ML_DATA
            print(f'    {label}  {held.relative_to(ROOT)}/{stem}  {reason}')
        if len(entries) > 10:
            print(f'    ... and {len(entries) - 10} more {label.lower()}')
    for side, verdicts in freshness.items():
        held = PY_DATA if side == 'python' else ML_DATA
        for stem, recorded, current in verdicts.stale[:10]:
            print(f'    STALE  {held.relative_to(ROOT)}/{stem}  recorded {recorded[:12]} != source {current[:12]}')
        if len(verdicts.stale) > 10:
            print(f'    ... and {len(verdicts.stale) - 10} more on the {side} side')

    for side, names in orphans.items():
        held = PY_DATA if side == 'python' else ML_DATA
        print(f'{held.relative_to(ROOT)}: {len(names)} capture(s) name no roster example')
        for name in names[:10]:
            print(f'    {name}')
        if len(names) > 10:
            print(f'    ... and {len(names) - 10} more')

    if n_orphans:
        print(
            f'\n{n_orphans} orphaned capture(s). They are UNFINDABLE, not wrong: the join key is\n'
            'the roster path, so a renamed example strands its capture under the old name.\n'
            'Rename them to the current roster path, or remove them if the example is gone.'
        )
    else:
        print('every capture on both sides names a roster example')
    if n_stale:
        print(
            f'\n{n_stale} STALE capture(s). The source has been edited since the capture was\n'
            'written, so every verdict resting on one compares two generations of the same\n'
            'example. Re-run the example on the side that is stale.'
        )
    if n_unreadable:
        print(
            f'\n{n_unreadable} verdict(s) hit a file that would NOT READ -- the capture, or the source it\n'
            'would be checked against. Each UNREADABLE line above names which. This is not a gate: a\n'
            'partial HDF5 file is what a run_capped kill inside `save -v7.3` leaves behind, and a file\n'
            'nobody can read says nothing either way about whether any capture is stale. Re-run the\n'
            'example, restore the source, or delete the file.'
        )
    return 1 if n_orphans or n_stale else 0


def built_path() -> Path:
    """Where `build` records the date it wrote TABLE: beside TABLE, wherever TABLE points.

    A file of its own, because the date belongs to the verdicts and git cannot
    date them. A hand edit to TABLE -- re-keying a renamed example, which
    changes no verdict -- is a commit like any build, so dating by the table's
    last commit would let such an edit re-date the verdicts. Derived from
    TABLE rather than named beside it,
    so a test that points TABLE at a sandbox cannot re-date the real one.
    """

    return TABLE.with_suffix('.built')


def built_on() -> str:
    """The date `build` last wrote TABLE. A missing or malformed record is an error, never a guess."""

    return datetime.date.fromisoformat(built_path().read_text(encoding='utf-8').strip()).isoformat()


def build() -> None:
    """Join the captures and both runtime tables into TABLE, date it, and report what was compared."""
    py_rt = read_runtimes(PY_RUNTIMES)
    ml_rt = read_runtimes(ML_RUNTIMES)
    fits = read_fit_comparables()

    # The roster, through the two runtime tables, and NOTHING else -- see
    # "A CAPTURE FILENAME IS NOT PROOF THAT AN EXAMPLE EXISTS" above.
    examples = sorted(set(py_rt) | set(ml_rt))
    orphans = capture_orphans(examples)
    # The instrumented copy each example's MATLAB side runs, from the roster
    # rather than by suffix swap: a row's two trees need not share a name
    counterparts = {row.py: row.m_file for row in read_roster(ROSTER)}

    rows = []
    # Example sources that would not read: each reads 'no' below, and is named. The MATLAB copy is read only
    # when the .py calls the hook, so an unreadable copy behind a bare .py reads 'no' and is not named
    unreadable_sources = []
    for example in examples:
        stem = example[: -len('.py')].replace('/', '__')
        py_path, ml_path = PY_DATA / f'{stem}.npz', ML_DATA / f'{stem}.mat'

        if py_path.exists() and ml_path.exists():
            result = compare_example(py_path, ml_path, fits.get(example))
        else:
            missing = []
            if not py_path.exists():
                missing.append('python')
            if not ml_path.exists():
                missing.append('matlab')
            result = {
                'verdict': f'MISSING({"+".join(missing)})',
                'max_rel_diff': UNKNOWN,
                'worst_key': UNKNOWN,
                'keys_compared': UNKNOWN,
                'keys_python_only': UNKNOWN,
                'keys_matlab_only': UNKNOWN,
            }

        # Whether both sides carry a capture call: '-' off the roster, where no
        # .m can be named, and 'no' when either side has none or will not read
        counterpart = counterparts.get(example)
        if counterpart is None:
            instrumented = UNKNOWN
        else:
            try:
                both = calls_capture(ROOT / 'src' / 'spintropy' / 'examples' / example) and calls_capture(
                    MATLAB_EXAMPLES / counterpart
                )
            except OSError as err:
                both = False
                unreadable_sources.append(f'{example}: {why_unreadable(err)}')
            instrumented = 'yes' if both else 'no'

        p, m = py_rt.get(example, {}), ml_rt.get(example, {})
        row = {
            'example': example,
            **result,
            'python_compute_s': p.get('compute_s', UNKNOWN),
            'matlab_compute_s': m.get('compute_s', UNKNOWN),
            'compute_speedup': ratio_if_both_passed(p, m, 'compute_s'),
            'python_wall_s': p.get('measured_s', UNKNOWN),
            'matlab_wall_s': m.get('measured_s', UNKNOWN),
            'wall_speedup': ratio_if_both_passed(p, m, 'measured_s'),
            'python_peak_mb': p.get('peak_rss_mb', UNKNOWN),
            'matlab_peak_mb': m.get('peak_rss_mb', UNKNOWN),
            'memory_ratio': ratio_if_both_passed(p, m, 'peak_rss_mb'),
            'python_gpu': p.get('gpu_used', UNKNOWN),
            'matlab_gpu': m.get('gpu_used', UNKNOWN),
            'instrumented': instrumented,
        }
        rows.append(row)

    TABLE.write_text(
        '\t'.join(HEADER) + '\n' + '\n'.join('\t'.join(r[c] for c in HEADER) for r in rows) + '\n',
        encoding='utf-8',
    )
    built_path().write_text(datetime.date.today().isoformat() + '\n', encoding='utf-8')
    # `_rows` on both names because `missing` is already a list of SIDE names
    # inside the loop above, and mypy is right to call the reuse a type error.
    unreadable_rows = [r for r in rows if r['verdict'].startswith('UNREADABLE')]
    missing_rows = [r for r in rows if r['verdict'].startswith('MISSING')]
    print(f'wrote {TABLE.relative_to(ROOT)} ({len(rows)} examples)')
    print(f'  {len(rows) - len(unreadable_rows) - len(missing_rows)} have captures on both sides and were compared')
    print(f'  {len(missing_rows)} are missing at least one side')
    if unreadable_rows:
        # Named here for the same reason `captures` names them: `BadZipFile:
        # File is not a zip file` does not say which capture it was.
        print(f'  {len(unreadable_rows)} have a capture that would NOT OPEN and were not compared:')
        for entry in unreadable_rows[:10]:
            print(f'      {entry["example"]}  [{entry["worst_key"]}]')
        if len(unreadable_rows) > 10:
            print(f'      ... and {len(unreadable_rows) - 10} more')
    if unreadable_sources:
        # Named, so that a source that would not read is not taken for one
        # with no capture call: both read 'no'
        print(f'  {len(unreadable_sources)} example source(s) would NOT READ, so their `instrumented` reads no:')
        for entry in unreadable_sources[:10]:
            print(f'      {entry}')
        if len(unreadable_sources) > 10:
            print(f'      ... and {len(unreadable_sources) - 10} more')
    # Loud, because a MISSING row and an orphaned capture are the same science
    # seen from two ends, and the pair is invisible if only one is reported.
    stranded = sum(len(v) for v in orphans.values())
    if stranded:
        print(
            f'  {stranded} capture(s) name NO roster example and were ignored '
            f'(python {len(orphans["python"])}, matlab {len(orphans["matlab"])}).\n'
            '      Some MISSING rows above are these, stranded under a pre-rename name.\n'
            '      Run `compare_corpus.py captures` for the list.'
        )


def report() -> None:
    """Summarise TABLE: the verdict counts, the worst disagreements, and the speed and memory ratios."""
    rows = list(read_runtimes(TABLE).values())
    if not rows:
        raise SystemExit(f'{TABLE.relative_to(ROOT)} does not exist yet -- run `build` first.')

    print('OUTPUT AGREEMENT')
    order = ['IDENTICAL', 'TIGHT', 'CLOSE', 'LOOSE', 'DIFFER', 'NAN_MISMATCH', 'SHAPE_MISMATCH', 'KEY_MISMATCH']
    for verdict in order:
        n = sum(1 for r in rows if r['verdict'] == verdict)
        if n:
            print(f'  {n:5d}  {verdict}')
    missing = [r for r in rows if r['verdict'].startswith('MISSING')]
    line = f'  {len(missing):5d}  MISSING (no capture on one or both sides)'
    # A table built before the `instrumented` column has no split to give. A row
    # off the roster reads '-', and is counted apart, so that no reader takes it
    # for a row whose two sides both call the hook
    if any('instrumented' in r for r in rows):
        uncalled = sum(1 for r in missing if r['instrumented'] == 'no')
        line += f', of which {uncalled} have a side with no capture call'
        off_roster = sum(1 for r in missing if r['instrumented'] == UNKNOWN)
        if off_roster:
            line += f', and {off_roster} off the roster (instrumentation unknown)'
    print(line)
    unreadable = sum(1 for r in rows if r['verdict'].startswith('UNREADABLE'))
    if unreadable:
        print(f'  {unreadable:5d}  UNREADABLE (a capture on one or both sides would not open)')

    bad = [r for r in rows if r['verdict'] in ('DIFFER', 'NAN_MISMATCH', 'SHAPE_MISMATCH', 'KEY_MISMATCH')]
    if bad:
        print(f'\nDISAGREEMENTS -- {len(bad)}, worst first')
        for r in sorted(bad, key=lambda r: -_as_float(r['max_rel_diff']))[:25]:
            print(f'  {r["max_rel_diff"]:>10s}  {r["verdict"]:<14s} {r["example"]}  [{r["worst_key"]}]')

    # Body time first, because it is the column that says something about the
    # port; wall time second, because it is what a user waits for. Reporting
    # only the second would credit Python with MATLAB's start-up.
    for column, label in (('compute_speedup', 'COMPUTE'), ('wall_speedup', 'WALL')):
        py_col = 'python_' + column.removesuffix('_speedup') + '_s'
        ml_col = 'matlab_' + column.removesuffix('_speedup') + '_s'
        speedups = [(r, _as_float(r[column])) for r in rows if r[column] != UNKNOWN]
        if not speedups:
            continue
        wins = sum(1 for _, s in speedups if s > 1)
        print(f'\nSPEED ({label}) -- Python is faster in {wins} / {len(speedups)} compared examples')
        print('  slowest relative to MATLAB:')
        for r, s in sorted(speedups, key=lambda t: t[1])[:10]:
            print(f'    {s:6.2f}x  python {r[py_col]:>8s}s  matlab {r[ml_col]:>8s}s  {r["example"]}')

    mems = [(r, _as_float(r['memory_ratio'])) for r in rows if r['memory_ratio'] != UNKNOWN]
    if mems:
        wins = sum(1 for _, m in mems if m > 1)
        print(f'\nMEMORY -- Python uses less in {wins} / {len(mems)} compared examples')
        for r, m in sorted(mems, key=lambda t: t[1])[:10]:
            print(
                f'    {m:6.2f}x  python {r["python_peak_mb"]:>9s}MB  matlab {r["matlab_peak_mb"]:>9s}MB  {r["example"]}'
            )


def _as_float(text: str) -> float:
    """A table cell as a float, 0.0 for anything that is not a number."""
    try:
        return float(text)
    except ValueError:
        return 0.0


def main(argv: list[str]) -> int:
    """Run the subcommand argv names; print the usage and return 2 for any other."""
    if len(argv) < 2 or argv[1] not in ('build', 'report', 'captures'):
        print(__doc__)
        return 2
    PY_DATA.mkdir(parents=True, exist_ok=True)
    ML_DATA.mkdir(parents=True, exist_ok=True)
    if argv[1] == 'captures':
        return captures()
    build() if argv[1] == 'build' else report()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
