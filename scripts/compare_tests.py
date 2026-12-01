"""Join the MATLAB and Python runs of upstream's oracle suite into one table.

The two recordings come from `scripts/run_test_parity.sh`, which produces them
in the same run:

    tmp/test_parity/matlab.json     scripts/matlab_benchmarks/run_test_parity.m
    tmp/test_parity/python.json     pytest -p spintropy._testrecord

and this writes `Validation/test_parity.tsv`, one row per test, answering the
three questions the harness exists for: did MATLAB pass, did Python pass, and
how far apart are their numbers.

THE JOIN KEY IS THE FUNCTION NAME, NOT THE MANIFEST id
-------------------------------------------------------
Both sides carry the test's file basename verbatim -- MATLAB as
`test_entry(...,'test_ppm_hz_roundtrip')`, Python as the module filename --
so the join needs no derivation at all. A single colon rather than the reST
`::` below is deliberate: ruff formats a literal block as Python, and these
three lines happen to parse as one, so `::` turns the paths into arithmetic.

    test_ppm_hz_roundtrip
    Spinach-main-live/tests/kernel/test_ppm_hz_roundtrip.m
    src/spintropy/tests/kernel/test_ppm_hz_roundtrip.py

The manifest `id` looks like the obvious key and is not one. It is written by
hand in `test_manifest.m` rather than derived from the path, and it can
disagree with the filename: `examples/dynamic_examples_smoke` is in
`tests/kernel/`, `kernel/dynamic_integrity_includes_mex` drops the file's
`_suite`, and both `optimcon/*` entries are `tests/kernel/test_optimcon_*.m`.
Joining on it would silently drop such tests. It is carried as a column
because it is what upstream's own runner prints.

Within a test, checks join on the label passed to `test_close`/`test_true`,
which the port carries over verbatim from the `.m`. A label present on one
side only is counted and reported rather than dropped -- that is what a
divergence between the two suites looks like before it is a divergence between
the two implementations.

An unpaired label also GATES, but only when it could have paired: a test
whose shared checks pass, with checks only one side ran, is `CHECK_MISMATCH`
rather than a passing band. The labels that can never pair fall into a few
classes, which is why the gate is a structural rule plus a few named entries
rather than a long allow-list:

  - a bare `PASS:` or `SKIP:` a test appended to `result.messages` itself,
    bypassing `test_close`/`test_true`. These carry no numbers, and the
    Python ports have no `result` object to append to, so they can NEVER
    pair. That is detectable rather than declarable: see `unpairable()`.
  - `lorentzcon MEX tiny segment endpoints`, which the `.m` gates on
    `exist('lorentzcon','file')==3` -- a compiled MEX, which Spintropy does
    not ship. The port carries the check behind a `False` flag and records
    the reason as `DIV: b79160652f3c50f8065bdf`.
  - `distrib_dim reconstruction` / `distrib_dim toolbox unavailable`, which
    are the two branches of ONE upstream `if/else` on Parallel Computing
    Toolbox availability, written with a DIFFERENT LABEL on each branch.
    MATLAB has the toolbox and Python does not, so the same check records
    under two names.
  - `cubic_roots triple root`, which MATLAB passes only because `cubic_roots`
    resolves to its committed MEX, a closed-form solve. The `.m` that
    Spintropy ports fails the same check under MATLAB with the same message,
    so the port carries it behind a `False` flag
    (`DIV: c41270a0e2e0dae64f6f29`), as it does the lorentzcon check.

All but the first are `PAIRING_EXEMPT`. Everything else that is unpaired and
carries numbers takes the row to `CHECK_MISMATCH`.

THE METRIC, AND WHY IT IS SCALED BY THE TOLERANCE
-------------------------------------------------
Both sides measure the same thing: `error_norm`, the distance from an
independently known analytic reference. So per check::

    divergence = |error_norm_matlab - error_norm_python| / limit

where `limit` is the check's own `abs_tol + rel_tol*max(1,||reference||)`.
The test row carries the worst divergence over its checks.

The obvious alternative -- a relative difference between the two error norms --
is wrong here, and badly. Two implementations sitting at 1e-16 and 3e-16 are
both exact to machine precision, and a relative comparison calls that a 67%
disagreement. Scaling by the tolerance instead asks the question the test
itself asks: how much of the allowed slack does the gap between the two
implementations consume. A `DIFFER` verdict therefore means something precise
-- the two languages differ by more than this check's own tolerance permits,
even though both passed, which is exactly the case a pass/fail column hides.

WHY THERE IS NO "BIT IDENTICAL" COLUMN
--------------------------------------
For the reason `compare_corpus.py` gives at length: different BLAS, different
`expm`, different summation order. IDENTICAL is still reported when it happens,
because for exactly-representable results it does.

THE MATLAB NUMBERS ARE FOUR SIGNIFICANT FIGURES, AND THAT IS ENOUGH
--------------------------------------------------------------------
`test_close.m` records its numbers as text -- `num2str(error_norm,'%.3e')` --
and this parses them back rather than diverging from upstream to capture them
at full precision. The rounding is ~1e-4 relative, which against a DIFFER
threshold of 1.0 contributes a divergence of order 1e-4 at the very worst and
1e-10 for a typical machine-precision check. The Python side is recorded at
full precision by `spintropy._testrecord`.

A FAILING TEST REPORTS EVERY CHECK
----------------------------------
`test_close.m` and `test_true.m` do not `error()` on a failed check: they
append `FAIL: <detail>` to `result.messages`, push the bare `<detail>` onto
`result.failures`, and hand the record to `test_record.m`, a persistent
singleton that survives the stack unwind when a later statement in the same
test throws. Upstream's `run_tests.m` and this harness's own
`scripts/matlab_benchmarks/run_test_parity.m` both decide a returning test's
status from `result.failures` rather than from whether it threw, and both
retrieve the retained record in their catch branch. So a failing MATLAB test
evaluates and reports ALL of its checks, and so does one that dies part way
through. The Python helpers accumulate in the same way:
`src/spintropy/tests/lib/test_close.py` calls `record_failure()` and returns,
and the `pytest_runtest_call` wrapper in `src/spintropy/tests/conftest.py`
raises once the body has finished. The parser below reads the MATLAB side; the
Python side arrives already structured from `spintropy._testrecord`.

A difference in check counts never moves a verdict. `verdict_for` returns at
the status branch: STATUS_MISMATCH, BOTH_FAIL and BOTH_SKIP are all decided
before `compared` or `gating_unpaired` is consulted, so CHECK_MISMATCH is
structurally unreachable on any row where either side failed or skipped. A
FAIL row can still report fewer checks on one side, when an exception ends
that side's body before its later checks.

THE SIX FAILURE MESSAGE FORMATS, AND THE ONE ASYMMETRY THAT BITES
-------------------------------------------------------------------
A passing and a failing `test_close` name the same quantity differently:
`tolerance=` when the check passed and `limit=` when it did not. Nothing else
separates the two numeric forms, and it is upstream's asymmetry rather than a
transcription slip here:

    FAIL: <label>, error=<e>, limit=<t> -- <why>
    FAIL: <label> -- size mismatch
    FAIL: <label> -- observed value contains NaN or Inf
    FAIL: <label> -- reference value contains NaN or Inf
    FAIL: <label> -- comparison produced a non-finite scalar
    FAIL: <label> -- <why>

The first is a comparison that exceeded its tolerance. The next four are
`test_close.m` reporting that no comparison could be made at all; the last is
`test_true.m`. Those five carry no numbers and no trailing period. They are
recorded as FAIL checks with `error_norm` and `limit` of None, which is what
they are: the label still has to pair with the Python side, and there is
nothing to compare once it has.

A test that calls `error('FAILED: ...')` itself, bypassing the lib, reaches
`record['error']` through the driver's catch branch, which is not parsed for
checks either.

`result.error` is not parsed at all now, and must not be. The driver builds it
as `strjoin(result.failures,'; ')`, and one upstream `why` already contains
`; ` -- the `smack destructive-path inventory` check in
test_dynamic_integrity_includes_mex_suite.m -- so splitting it back apart
would cut that detail in two. The same details arrive one per line in
`messages`, already separated and already carrying their prefix.

WHICH MATLAB RAN THE SUITE
--------------------------
`matlab_release`, the last column, names the release that ran the MATLAB side,
spelt as `Validation/matlab_runtimes.tsv` spells it: `R2026a`, or `R2025b+shim`
when `spinach_fix_path.m` had to answer upstream's R2026a release check for an
older MATLAB, such as R2025b. `release_label()` composes it
from the two fields `run_test_parity.m` writes beside `tests`, `matlab_release`
and `release_shim`. A row with no MATLAB side reads `-`, and so does every row
of a recording made before those fields existed. The column is appended rather
than inserted, so that no column moves. The published physics page does not
show it: the page is rendered from a named set of columns, and this is not one
of them.

    .venv/bin/python scripts/compare_tests.py
    .venv/bin/python scripts/compare_tests.py tmp/other/matlab.json tmp/other/python.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MATLAB_JSON = ROOT / 'tmp' / 'test_parity' / 'matlab.json'
PYTHON_JSON = ROOT / 'tmp' / 'test_parity' / 'python.json'
TABLE = ROOT / 'Validation' / 'test_parity.tsv'

UNKNOWN = '-'

# What `run_test_parity.m` may record as `matlab_release`: the release as
# MATLAB's `matlabRelease` reports it, R<year>a or R<year>b, and nothing else.
RELEASE_NAME = re.compile(r'R\d{4}[ab]')

# Guards the denominator when a check declares a zero tolerance.
TINY = 1e-300

# Unpaired checks exempt from the gate, keyed (test, label), each with the reason
# it can never pair; bare `PASS:`/`SKIP:` messages are left to `unpairable()`. A
# reason is about the two RUNTIMES (a missing toolbox, an absent MEX), never an
# incomplete port, which is what this gate exists to report
PAIRING_EXEMPT = {
    ('test_dynamic_remaining_core_suite', 'lorentzcon MEX tiny segment endpoints'): (
        "the .m gates this on exist('lorentzcon','file')==3, a compiled MEX that Spintropy "
        'does not ship; the port carries the check behind a False flag, DIV: b79160652f3c50f8065bdf'
    ),
    ('test_dynamic_cubic_mex_suite', 'cubic_roots triple root'): (
        'MATLAB resolves cubic_roots to the committed MEX, a closed-form solve; the .m that Spintropy ports '
        'fails this check under MATLAB too, and the PI ruled it MATLAB-only on 2026-09-15; the port carries '
        'the check behind a False flag, DIV: c41270a0e2e0dae64f6f29'
    ),
    ('test_dynamic_remaining_parallel_suite', 'distrib_dim reconstruction'): (
        'the MATLAB branch of one upstream if/else on Parallel Computing Toolbox availability, '
        'which labels its two branches differently; this box has the toolbox under MATLAB'
    ),
    ('test_dynamic_remaining_parallel_suite', 'distrib_dim toolbox unavailable'): (
        'the other branch of the same if/else, which is the one the Python port takes'
    ),
}

HEADER = [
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
    # Last, so that no column before it moves: see release_label()
    'matlab_release',
]

# Agreement bands, tightest first, in units of the check's own tolerance.
# DIFFER begins at 1.0 because that is where the gap between the two
# implementations exceeds what the test itself was willing to allow.
BANDS = (
    ('TIGHT', 1e-6),
    ('CLOSE', 1e-3),
    ('LOOSE', 1.0),
)

# The verdicts that mean the two languages disagree, worst first. These are
# the rows printed individually at the end of a run.
DISAGREEMENTS = ('MISSING(matlab)', 'MISSING(python)', 'STATUS_MISMATCH', 'DIFFER', 'CHECK_MISMATCH')

# The two numeric forms, which are the only ones carrying an error norm.
# test_close.m: 'PASS: <label>, error=<e>, tolerance=<t> -- <why>' and
#               'FAIL: <label>, error=<e>, limit=<t> -- <why>'
ML_CLOSE_PASS = re.compile(r'^PASS: (?P<label>.*?), error=(?P<error>[^,]+), tolerance=(?P<limit>\S+) -- (?P<why>.*)$')
ML_CLOSE_FAIL = re.compile(r'^FAIL: (?P<label>.*?), error=(?P<error>[^,]+), limit=(?P<limit>\S+) -- (?P<why>.*)$')

# test_true.m: 'PASS: <label> -- <why>'
ML_TRUE_PASS = re.compile(r'^PASS: (?P<label>.*?) -- (?P<why>.*)$')

# test_true.m on a failed condition, and test_close.m's four details for a
# comparison it could not make: a label, a ` -- ` and no numbers. The text after
# the separator is discarded, since the join key is the label.
# THIS MUST BE TRIED AFTER ML_CLOSE_FAIL: it also matches a failing numeric line,
# taking the numbers into the label. ML_BARE_PASS is the same trap, so it is last
ML_DETAIL_FAIL = re.compile(r'^FAIL: (?P<label>.*?) -- (?P<detail>.*)$')

# A message a test appended itself, bypassing the two lib helpers: no numbers
# and no ` -- `, and no way for a Python port to emit it, so it lands in
# checks_matlab_only. Every such message upstream is a `PASS:` or a `SKIP:`, so
# there is no FAIL counterpart, which would only mute the unparsed-message alarm
ML_BARE_PASS = re.compile(r'^PASS: (?P<label>.*)$')
ML_SKIP = re.compile(r'^SKIP: (?P<label>.*)$')


def _outcome(status: str) -> str:
    """Reduce a status to what MATLAB is able to express, for comparison.

    MATLAB's runner knows only PASS and FAIL, so a Python XFAIL/XPASS has to
    be mapped onto one of them before the two can be compared at all. An
    expected failure is a failure; an unexpected pass is a pass.
    """

    return {'XFAIL': 'FAIL', 'XPASS': 'PASS'}.get(status, status)


def band_of(divergence: float) -> str:
    """Name the agreement band a tolerance-scaled divergence falls in."""

    if divergence == 0.0:
        return 'IDENTICAL'
    for name, ceiling in BANDS:
        if divergence <= ceiling:
            return name
    return 'DIFFER'


def parse_matlab_checks(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Recover the per-check outcome and numbers from what the .m wrote as text.

    `result.messages` is carried verbatim by the driver so that the format is
    understood in exactly one place, which is here. It is also the only place
    the checks are: every check the test reached appears there whether it
    passed or failed, and the ones a test completed before a MATLAB error are
    there too, because `test_record.m` retains the record across the stack
    unwind and the driver reads it back in its catch branch.

    `record['error']` is NOT read for checks. It carries either the joined
    failure details, which are already here one per line and better separated,
    or a MATLAB error message, which is the test not finishing rather than a
    check. See the docstring section on the six failure formats.

    The patterns are tried most specific first, and that ordering is
    load-bearing rather than tidy -- see the comment on ML_DETAIL_FAIL.
    """

    checks: dict[str, dict[str, Any]] = {}
    failed = 0

    for message in record.get('messages', []):
        text = str(message).strip()

        matched = ML_CLOSE_PASS.match(text)
        if matched:
            checks[matched['label']] = {
                'status': 'PASS',
                'error_norm': _as_float(matched['error']),
                'limit': _as_float(matched['limit']),
            }
            continue

        matched = ML_CLOSE_FAIL.match(text)
        if matched:
            checks[matched['label']] = {
                'status': 'FAIL',
                'error_norm': _as_float(matched['error']),
                'limit': _as_float(matched['limit']),
            }
            failed += 1
            continue

        matched = ML_TRUE_PASS.match(text)
        if matched:
            checks[matched['label']] = {'status': 'PASS', 'error_norm': None, 'limit': None}
            continue

        # A failed logical check, or a comparison test_close.m could not make.
        # Recorded as the FAIL it is, with no numbers, rather than dropped:
        # a dropped MATLAB label becomes a Python-only one and misreports the
        # row as a disagreement about which checks exist.
        matched = ML_DETAIL_FAIL.match(text)
        if matched:
            checks[matched['label']] = {'status': 'FAIL', 'error_norm': None, 'limit': None}
            failed += 1
            continue

        matched = ML_SKIP.match(text)
        if matched:
            checks[matched['label']] = {'status': 'SKIP', 'error_norm': None, 'limit': None}
            continue

        matched = ML_BARE_PASS.match(text)
        if matched:
            checks[matched['label']] = {'status': 'PASS', 'error_norm': None, 'limit': None}
            continue

        # An unparseable message is a format drift in upstream's lib, which
        # would silently empty this table if it were ignored
        print(f'  note: unparsed MATLAB message in {record.get("key", "?")}: {text!r}', file=sys.stderr)

    _warn_on_contradiction(record, failed)

    return checks


def _warn_on_contradiction(record: dict[str, Any], failed: int) -> None:
    """Complain when a MATLAB record disagrees with its own messages.

    Neither of these can happen while the driver and upstream's test library
    are the pair this parser was written against, which is exactly why they
    are checked: a silently green MATLAB half of the table is the one way this
    harness can fail that looks like success.
    """

    key = record.get('key', '?')

    # A driver that takes its status from whether feval() threw books a test
    # whose checks merely failed as a pass, because the lib records a failure
    # and returns normally
    if failed and str(record.get('status', '')) == 'PASS':
        print(
            f'  note: {key} is recorded PASS but carries {failed} FAIL message(s) -- the driver that '
            'wrote this JSON is deciding status from a thrown exception, which tests/lib/ no longer does',
            file=sys.stderr,
        )

    # test_close.m and test_true.m write messages and failures in the same
    # block, so the counts cannot differ; an older recording has no failures.
    # The shape is checked first, since len() of a bare string counts characters
    recorded = record.get('failures')
    if recorded is not None and not isinstance(recorded, list):
        print(
            f'  note: {key} carries result.failures as {type(recorded).__name__} rather than a list, '
            'so its entries could not be counted against the FAIL messages',
            file=sys.stderr,
        )
    elif recorded is not None and len(recorded) != failed:
        print(
            f'  note: {key} carries {failed} FAIL message(s) against {len(recorded)} entries in '
            'result.failures, which test_close.m and test_true.m write in the same block',
            file=sys.stderr,
        )


def python_checks(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The per-check numbers `spintropy._testrecord` wrote, keyed by label."""

    return {
        check['label']: {
            'status': check['status'],
            'error_norm': check['error_norm'],
            'limit': check['limit'],
        }
        for check in record.get('checks', [])
    }


def unpairable(check: dict[str, Any]) -> bool:
    """True for a MATLAB check the Python side has no way to emit.

    A test that appends its own `PASS:`/`SKIP:` line to `result.messages`,
    rather than going through `test_close`/`test_true`, records no error norm
    and no limit. The Python ports have no `result` object to append to, so
    such a label can never appear on both sides however complete the port is.
    Detecting that from the record is better than listing the tests it happens
    in, because the set moves whenever upstream adds a message.

    The test is "carries no numbers", which is WIDER than "appended by a test":
    every `test_true` check answers True to it, and so does every `test_close`
    failure that records a detail instead of a comparison. Both of those CAN
    pair, so what this filter really says is that an unpaired MATLAB label with
    nothing to compare is not worth failing a row over. Narrowing it to the
    bare lines would make CHECK_MISMATCH reachable on an unpaired `test_true`
    label, and whether those are defects or documented port divergences needs
    a MATLAB run to decide.
    """

    return check.get('error_norm') is None and check.get('limit') is None


def gating_unpaired(
    key: str,
    matlab: dict[str, dict[str, Any]],
    python: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """The unpaired labels that SHOULD have paired, per side.

    Structurally unpairable MATLAB messages and `PAIRING_EXEMPT` entries are
    filtered out; what survives is a real disagreement between the two suites
    about which checks exist, which is what `CHECK_MISMATCH` is for.

    The structural filter is one-directional on purpose. MATLAB can append a
    message the port cannot mirror; the reverse does not hold, because the port
    is written from the `.m` and any check it runs has a counterpart there. So
    a Python-only label always gates unless it is named.
    """

    only_matlab = [
        label
        for label in matlab
        if label not in python and not unpairable(matlab[label]) and (key, label) not in PAIRING_EXEMPT
    ]
    only_python = [label for label in python if label not in matlab and (key, label) not in PAIRING_EXEMPT]

    return only_matlab, only_python


def compare_checks(
    matlab: dict[str, dict[str, Any]],
    python: dict[str, dict[str, Any]],
) -> tuple[float | None, str, int, int, int]:
    """Worst divergence over the checks both sides ran, and the counts."""

    shared = [label for label in python if label in matlab]
    only_matlab = len(matlab) - len(shared)
    only_python = len(python) - len(shared)

    worst: float | None = None
    worst_label = UNKNOWN

    for label in shared:
        ml_error = matlab[label]['error_norm']
        py_error = python[label]['error_norm']

        # A logical check has no numeric content on either side
        if ml_error is None or py_error is None:
            continue

        # Prefer the Python limit: same formula, same reference, full
        # precision rather than the .m's four significant figures
        limit = python[label]['limit'] or matlab[label]['limit'] or 0.0
        scale = limit if limit > 0 else max(abs(ml_error), abs(py_error), TINY)

        divergence = abs(ml_error - py_error) / scale
        if worst is None or divergence > worst:
            worst, worst_label = divergence, label

    return worst, worst_label, len(shared), only_matlab, only_python


def verdict_for(
    matlab: dict[str, Any] | None,
    python: dict[str, Any] | None,
    worst: float | None,
    compared: int,
    ml_checks: int,
    py_checks: int,
    gating: tuple[list[str], list[str]] = ([], []),
) -> str:
    """The one-word answer for this test, status first and numbers second."""

    if matlab is None:
        return 'MISSING(matlab)'
    if python is None:
        return 'MISSING(python)'

    # An xfail compares as the failure it is: a disagreement against a MATLAB
    # PASS, an agreement against a MATLAB FAIL. The status column still shows
    # XFAIL
    ml_status = _outcome(matlab['status'])
    py_status = _outcome(python['status'])

    if ml_status != py_status:
        return 'STATUS_MISMATCH'
    if ml_status == 'FAIL':
        return 'BOTH_FAIL'
    if ml_status == 'SKIP':
        return 'BOTH_SKIP'

    # Both passed: first which checks ran, then how closely they agree, since a
    # band over the shared checks says nothing about checks only one side ran
    if compared == 0:
        return 'CHECK_MISMATCH' if (ml_checks or py_checks) else 'NO_CHECKS'
    if gating[0] or gating[1]:
        return 'CHECK_MISMATCH'
    if worst is None:
        return 'NO_NUMERIC'
    return band_of(worst)


def release_label(recording: dict[str, Any]) -> str:
    """The release that ran a MATLAB recording, spelt as the runtime tables spell it.

    `run_test_parity.m` writes `matlab_release`, the release MATLAB reports,
    and `release_shim`, true when `spinach_fix_path.m` had to answer upstream's
    R2026a release check for an older MATLAB. The label is the release, with
    `+shim` appended when the shim answered: `R2026a`, or `R2025b+shim`. That is
    how `oneoff_release` in `scripts/lib/oneoff_job.sh` writes ledger field 13,
    and so how the `matlab_release` column of `Validation/matlab_runtimes.tsv`
    reads.

    A recording with neither field was made before they existed, and reads
    UNKNOWN. One field without the other, a release that is not R<year>a or
    R<year>b in full, or a shim that is not a JSON boolean raises ValueError:
    a label the table could not trust is refused rather than guessed.
    """

    has_release = 'matlab_release' in recording
    has_shim = 'release_shim' in recording

    # A recording made before run_test_parity.m wrote either field
    if not has_release and not has_shim:
        return UNKNOWN

    # The driver writes both or neither, so one alone is not its recording
    if has_release != has_shim:
        present, absent = ('matlab_release', 'release_shim') if has_release else ('release_shim', 'matlab_release')
        raise ValueError(f'the MATLAB recording names {present} without {absent}; run_test_parity.m writes both')

    # The release in full, and a shim that is a JSON boolean: 1 and 'true' are
    # refused, not read as true
    release = recording['matlab_release']
    shim = recording['release_shim']
    if not isinstance(release, str) or not RELEASE_NAME.fullmatch(release) or type(shim) is not bool:
        raise ValueError(
            f'the MATLAB recording names matlab_release={release!r} release_shim={shim!r}; '
            'expected R<year>a or R<year>b and a boolean'
        )

    return f'{release}+shim' if shim else release


def build(matlab_json: Path, python_json: Path) -> list[dict[str, str]]:
    """Join the two recordings into one row per test."""

    matlab_recording = _load(matlab_json)
    matlab_runs = {r['key']: r for r in matlab_recording['tests']}
    python_runs = {r['key']: r for r in _load(python_json)['tests']}

    # One MATLAB session ran every test, so one label serves every row with a
    # MATLAB side
    release = release_label(matlab_recording)

    rows: list[dict[str, str]] = []

    for key in sorted(set(matlab_runs) | set(python_runs)):
        ml = matlab_runs.get(key)
        py = python_runs.get(key)

        ml_checks = parse_matlab_checks(ml) if ml else {}
        py_checks = python_checks(py) if py else {}

        worst, worst_label, compared, only_ml, only_py = compare_checks(ml_checks, py_checks)
        gating = gating_unpaired(key, ml_checks, py_checks)
        verdict = verdict_for(ml, py, worst, compared, len(ml_checks), len(py_checks), gating)

        rows.append(
            {
                'test': key,
                'matlab_id': ml['id'] if ml else UNKNOWN,
                'matlab_status': ml['status'] if ml else 'MISSING',
                'python_status': py['status'] if py else 'MISSING',
                'verdict': verdict,
                'max_divergence': f'{worst:.3e}' if worst is not None else UNKNOWN,
                'worst_check': worst_label,
                'checks_compared': str(compared),
                'checks_matlab_only': str(only_ml),
                'checks_python_only': str(only_py),
                'matlab_s': f'{ml["elapsed_s"]:.3f}' if ml else UNKNOWN,
                'python_s': f'{py["elapsed_s"]:.3f}' if py else UNKNOWN,
                'matlab_error': _one_line(ml['error']) if ml else '',
                'python_error': _one_line(py['error']) if py else '',
                'matlab_release': release if ml else UNKNOWN,
                # Not in HEADER, so never written to the TSV: they let a
                # CHECK_MISMATCH name its labels, joined by newlines so that the
                # row stays dict[str, str]
                'gating_only_matlab': '\n'.join(gating[0]),
                'gating_only_python': '\n'.join(gating[1]),
            }
        )

    return rows


def write_table(rows: list[dict[str, str]]) -> None:
    """Write the tracked source of truth, tab separated."""

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    lines = ['\t'.join(HEADER)]
    lines += ['\t'.join(row[column] for column in HEADER) for row in rows]
    TABLE.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(rows: list[dict[str, str]]) -> int:
    """Print the summary, and return the number of cross-language failures."""

    print(f'\nwrote {TABLE.relative_to(ROOT)} ({len(rows)} tests)\n')

    # The release over the rows with a MATLAB side, which are those build() did
    # not mark MISSING: one label, UNKNOWN when no row has one, or every label
    # found, sorted, when they differ
    releases = sorted({row['matlab_release'] for row in rows if row['matlab_status'] != 'MISSING'})
    print(f'MATLAB release: {", ".join(releases) if releases else UNKNOWN}')

    for language in ('matlab', 'python'):
        counts: dict[str, int] = {}
        for row in rows:
            counts[row[f'{language}_status']] = counts.get(row[f'{language}_status'], 0) + 1
        summary = '  '.join(f'{status} {n}' for status, n in sorted(counts.items()))
        print(f'{language.upper():<7} {summary}')

    print('\nCROSS-LANGUAGE AGREEMENT')
    order = [
        'IDENTICAL',
        'TIGHT',
        'CLOSE',
        'LOOSE',
        'NO_NUMERIC',
        'NO_CHECKS',
        'BOTH_SKIP',
        'BOTH_FAIL',
        'CHECK_MISMATCH',
        'DIFFER',
        'STATUS_MISMATCH',
        'MISSING(matlab)',
        'MISSING(python)',
    ]
    for verdict in order:
        n = sum(1 for row in rows if row['verdict'] == verdict)
        if n:
            print(f'  {n:5d}  {verdict}')

    failures = [row for row in rows if row['verdict'] in DISAGREEMENTS]
    if failures:
        print(f'\nCROSS-LANGUAGE FAILURES -- {len(failures)}')
        for row in sorted(failures, key=lambda r: DISAGREEMENTS.index(r['verdict'])):
            print(f'  {row["verdict"]:<16s} {row["test"]}')
            print(f'                   MATLAB {row["matlab_status"]:<8s} Python {row["python_status"]}')
            if row['max_divergence'] != UNKNOWN and row['verdict'] == 'DIFFER':
                print(f'                   worst check "{row["worst_check"]}" at {row["max_divergence"]} of tolerance')
            # Name them: "3 MATLAB-only checks" is not actionable, and the
            # counts in the TSV include the structurally unpairable ones.
            for side in ('matlab', 'python'):
                for label in filter(None, row.get(f'gating_only_{side}', '').split('\n')):
                    print(f'                   {side.upper()}-only check "{label}"')
            if row['verdict'] == 'CHECK_MISMATCH':
                print(
                    f'                   {row["checks_matlab_only"]} checks only in MATLAB, '
                    f'{row["checks_python_only"]} only in Python'
                )
            for language in ('matlab', 'python'):
                if row[f'{language}_error']:
                    print(f'                   {language}: {row[f"{language}_error"][:150]}')
    else:
        print('\nCROSS-LANGUAGE FAILURES -- none')

    # Both sides failing is not a disagreement, but it is still red and
    # reporting only the disagreements would let it read as green
    both_fail = [row for row in rows if row['verdict'] == 'BOTH_FAIL']
    if both_fail:
        print(f'\nFAILING IN BOTH LANGUAGES -- {len(both_fail)}, so the suites agree that these are broken')
        for row in both_fail:
            print(f'  {row["test"]}')

    return len(failures)


def _load(path: Path) -> dict[str, Any]:
    """One side's JSON recording, or a stop that says how to produce it."""
    if not path.exists():
        raise SystemExit(f'{path} does not exist -- run scripts/run_test_parity.sh, which produces both recordings.')
    return json.loads(path.read_text(encoding='utf-8'))


def _as_float(text: str) -> float | None:
    """A recorded number as a float, or None when it is not one."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _one_line(text: str) -> str:
    """Collapse to one line: this field ends up in a tab separated table."""

    return ' '.join(str(text).split())


def main(argv: list[str]) -> int:
    """Join the two recordings, write the table, and return the number of cross-language failures."""
    matlab_json = Path(argv[0]) if len(argv) > 0 else MATLAB_JSON
    python_json = Path(argv[1]) if len(argv) > 1 else PYTHON_JSON

    rows = build(matlab_json, python_json)
    write_table(rows)
    return report(rows)


if __name__ == '__main__':
    # Non-zero when the two languages disagree, so the shell script and any
    # future CI can tell "ran and agreed" from "ran and did not"
    sys.exit(1 if main(sys.argv[1:]) else 0)
