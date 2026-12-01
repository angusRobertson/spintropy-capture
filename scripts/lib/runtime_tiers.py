"""How long an example takes, on a clock that means the same thing everywhere.

Shared by `scripts/example_runtimes.py` and `scripts/matlab_runtimes.py`,
which between them own the two runtime tables. The rule lives here rather than
in both because the two tables are joined against each other by
`compare_corpus.py`: a tier rule that drifted between them would compare a
Python row tiered one way against a MATLAB row tiered another, and the join
would report the difference as a fact about the port.

WHY A WALL CLOCK IS NOT ENOUGH
------------------------------
The corpus runs in two modes. `parallel` pins each example to ONE core and
runs many at once; `sequential` gives ONE example every core outside the
reserve. A wall time from one is not comparable to a wall time from the other:
an example timed in seconds on every core can take ten minutes on one, and a
parallel batch tiered on the first number cannot finish it.

WHY THE CORE COUNT CANNOT FIX IT
--------------------------------
The obvious repair is to scale by the cores the example was given. It does not
work, because how much those cores were worth is a property of the EXAMPLE:
across one directory of one tier, the ratio of one-core to many-core wall time
spans more than an order of magnitude. Nothing in a wall time says where an
example falls in that spread, so nothing derived from a wall time and a core
count can be trusted.

WHAT IS USED INSTEAD
--------------------
CPU time for the whole process tree, read from the cgroup the example already
runs in for its memory ceiling (`scripts/scope_exec.sh`, `cpu.stat`). It
measures what the example COST rather than how long it took on the share of
the machine it happened to get, so it is the same number in either mode and
needs no model of how well anything parallelises.

The tier is the tier of that number, which makes it a prediction of the
ONE-CORE wall time -- the conservative choice, and the one a parallel batch
needs. An example over-tiered on it gets a longer timeout in a slower stage;
an example under-tiered on it does not finish at all.

WHICH RUNS GIVE A TIER
----------------------
A PASS, whose time is what the example costs, and a TIMEOUT, whose time is a
floor under it (TIMED_STATUSES). Nothing else does. A FAIL's time is the time
to its crash, and a CAPPED's the time to its kill at the memory ceiling, so
neither says how long the example takes. A row without a tier is selected by
its declared tier, as an example never measured is.
"""

from __future__ import annotations

# Tier boundaries: scheduling decisions, not unit conversions, named after the
# taxonomy of Validation/corpus/tiers.txt. The seconds line is 100 s, not 60 s:
# a 70-second example costs a fast stage almost nothing, whereas promoting it
# to a stage that runs one example at a time gives it the whole machine for a
# minute
SECONDS_TIER_MAX = 100.0
MINUTES_TIER_MAX = 3600.0

# What `effective_tier` reports as the basis, and what each entitles you to
# claim. Ordered best to worst.
BASES = {
    'cpu': 'CPU time from the cgroup -- exact, and the same in either mode',
    'wall@1': 'wall time on ONE core, so wall time IS the CPU time',
    'bounded': 'a LOWER bound: more cores than one, or a timeout',
}

# The statuses whose time says how long an example takes: a PASS measures it
# and a TIMEOUT bounds it from below. See WHICH RUNS GIVE A TIER above.
TIMED_STATUSES = ('PASS', 'TIMEOUT')


def tier_of(seconds: float) -> str:
    """Bucket a runtime into the taxonomy's three tiers."""
    if seconds < SECONDS_TIER_MAX:
        return 'seconds'
    if seconds < MINUTES_TIER_MAX:
        return 'minutes'
    return 'hours'


def bound_of(seconds: float) -> str:
    """The tier of a runtime known only to be AT LEAST this long.

    A timeout says the example is slower than the cap, not how much slower, so
    it cannot be tiered like a measurement. But it is not nothing either: an
    example that ran 7200 s without finishing takes MORE than 7200 s, which
    puts it at hours or beyond. That is a proven floor, and recording it is
    the difference between learning from the run and not.

    Left UNKNOWN, a timed-out example would fall back to its DECLARED tier,
    which the selector uses when there is no measured one, and be re-selected
    into the very stage that had just failed to finish it.

    Written as ">=hours" so it can never be read as a measurement. Same idiom
    as `peak_source`, which already records `cgroup-lower-bound(timeout)`.
    """
    return f'>={tier_of(seconds)}'


def is_bound(tier: str) -> bool:
    """Is this tier a floor rather than a measurement?"""
    return tier.startswith('>=')


def cores_of(cores: int | None, mode: str | None) -> int | None:
    """How many cores one example had, from the ledger or from the mode.

    Recorded directly by current runs. Older ledgers predate the column, and
    for those the MODE still settles it in one direction: parallel
    mode pins every example to exactly one core, unconditionally, so a row
    labelled `parallel` had one core whether or not anyone wrote it down.

    That is reading an invariant, not guessing from an age. Sequential mode
    gets no such treatment -- the count there is `nproc` minus the reserve,
    both of which differ between boxes and between runs, so it comes back None
    and the tier is bounded rather than claimed.

    Rows with no mode at all get None too, and so are bounded. Their `workers`
    column is whatever the operator passed in WORKERS, not something the
    harness observed, so it is not evidence of the core count. Such a row
    costs one over-cautious run, and that run gives it a `cpu` basis for good.
    """
    if cores is not None and cores > 0:
        return cores
    if mode == 'parallel':
        return 1
    return None


def effective_tier(status: str, wall_s: float, cpu_s: float | None, cores: int | None) -> tuple[str, str] | None:
    """The tier of an example and the basis for it, on the one-core clock.

    Returns (tier, basis), where basis is a key of BASES, or None when the
    run's time is not its runtime: any status outside TIMED_STATUSES, a FAIL
    or a CAPPED among them. The builders leave such a row without a tier.
    See the module docstring for why CPU time is what this rests on, and
    which runs give a tier.

    A TIMEOUT is always bounded, whichever clock was used: the example ran
    past the cap without finishing, so the cap is a floor under its cost and
    never a measurement of it.
    """
    # Only a PASS or a TIMEOUT says anything about what the example costs
    if status not in TIMED_STATUSES:
        return None

    if cpu_s is not None:
        cost, basis = cpu_s, 'cpu'
    elif cores == 1:
        cost, basis = wall_s, 'wall@1'
    else:
        cost, basis = wall_s, 'bounded'

    if status == 'TIMEOUT':
        basis = 'bounded'

    return (bound_of(cost) if basis == 'bounded' else tier_of(cost)), basis
