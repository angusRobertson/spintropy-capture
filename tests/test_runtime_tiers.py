"""The tier rule that decides which batch an example runs in.

Not a port test -- `scripts/lib/runtime_tiers.py` has no MATLAB counterpart.
A wrong tier is expensive and silent: `dnp_solids/crosspol_powder_static_1.py`,
timed at 41.2 s in sequential mode and tiered `seconds` on that wall clock,
takes 627.5 s on the one core a parallel batch gives it. Nothing errors. The
batch simply does not finish.

The three cases below that carry real numbers are that case and the two
either side of it, so a future simplification of the rule has to break a
recorded measurement rather than an invented example.

A wrong tier also comes the other way, from a status whose time is not the
example's cost: a FAIL's time is its time to its crash.
`extremes/fluoroisooctane.py` failed on the Python side after 92.5 s of wall
and 75.836 s of CPU on 4 cores, which would tier it `seconds`, while its
MATLAB side ran out the 12-hour cap. The tests of that case carry its numbers.
"""

from __future__ import annotations

import sys

import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))

from runtime_tiers import bound_of, cores_of, effective_tier, is_bound, tier_of  # noqa: E402


@pytest.mark.parametrize(
    ('seconds', 'expected'),
    [
        (0.0, 'seconds'),
        (99.9, 'seconds'),
        # The seconds/minutes line is 100 s, not a minute: a scheduling decision about which batch an example
        # belongs in, whose names come from Validation/corpus/tiers.txt rather than from arithmetic
        (100.0, 'minutes'),
        (3599.9, 'minutes'),
        (3600.0, 'hours'),
    ],
)
def test_tier_boundaries(seconds: float, expected: str) -> None:
    assert tier_of(seconds) == expected


def test_bound_is_never_mistakable_for_a_measurement() -> None:
    assert bound_of(41.2) == '>=seconds'
    assert is_bound(bound_of(41.2))
    assert not is_bound(tier_of(41.2))


def test_cpu_time_outranks_the_wall_clock() -> None:
    """A sequential row tiers on what it COST, not on how long it took.

    The whole point of the cgroup CPU column: 41.2 s of wall on 28 cores and
    627 s of CPU is a `minutes` example whatever the wall clock says.
    """
    tier, basis = effective_tier('PASS', wall_s=41.2, cpu_s=627.0, cores=28)
    assert (tier, basis) == ('minutes', 'cpu')


def test_one_core_wall_time_is_its_own_cpu_time() -> None:
    """A one-core row with no CPU time is still exact: its wall time is its CPU time."""
    tier, basis = effective_tier('PASS', wall_s=26.1, cpu_s=None, cores=1)
    assert (tier, basis) == ('seconds', 'wall@1')


def test_many_cores_without_cpu_time_is_only_a_lower_bound() -> None:
    """The crosspol case: wall time on many cores is a floor under the cost, and no more.

    41.2 s on 28 cores says the example takes AT LEAST 41.2 s on one core and
    says nothing about how much more -- it takes 627.5 s. Claiming `seconds`
    here puts it in a batch that cannot finish it.
    """
    tier, basis = effective_tier('PASS', wall_s=41.2, cpu_s=None, cores=28)
    assert (tier, basis) == ('>=seconds', 'bounded')


def test_unknown_core_count_is_bounded_not_assumed() -> None:
    tier, basis = effective_tier('PASS', wall_s=41.2, cpu_s=None, cores=None)
    assert (tier, basis) == ('>=seconds', 'bounded')


def test_a_timeout_is_bounded_even_with_cpu_time() -> None:
    """A cap tells you the example is slower than the cap. That is all.

    It holds even when the CPU time is known, because the example did not
    finish: the CPU it had burned when it was killed is a floor under its
    cost, not a measurement of it.
    """
    tier, basis = effective_tier('TIMEOUT', wall_s=7200.4, cpu_s=7100.0, cores=1)
    assert (tier, basis) == ('>=hours', 'bounded')


@pytest.mark.parametrize('status', ['FAIL', 'CAPPED'])
@pytest.mark.parametrize(
    ('cpu_s', 'cores'),
    [
        # fluoroisooctane's Python FAIL as the sweep measured it: CPU time from the cgroup
        (75.836, 4),
        # The same wall on one core, where the wall would be the CPU time
        (None, 1),
        # And on many cores, where it would be a lower bound
        (None, 28),
    ],
)
def test_a_run_that_crashed_or_was_capped_gives_no_tier(status: str, cpu_s: float | None, cores: int) -> None:
    """A FAIL's time is the time to its crash, a CAPPED's the time to its kill.

    Neither is what the example costs, on any clock: fluoroisooctane failed in
    92.5 s and its MATLAB side ran out a 12-hour cap. Its tier must come from
    the declared taxonomy, which `guards_select_tier` reads only for a row
    with no measured tier.
    """
    assert effective_tier(status, wall_s=92.5, cpu_s=cpu_s, cores=cores) is None


def test_only_a_pass_or_a_timeout_is_timed() -> None:
    """The rule is a list of the statuses that ARE timed, so a status it does
    not know -- a NOPAIR row that kept an earlier wall time, or none at all --
    gives no tier rather than a tier by default."""
    statuses = ('PASS', 'TIMEOUT', 'FAIL', 'CAPPED', 'NOPAIR', '-')
    timed = {status for status in statuses if effective_tier(status, wall_s=50.0, cpu_s=50.0, cores=1) is not None}
    assert timed == {'PASS', 'TIMEOUT'}


@pytest.mark.parametrize(
    ('cores', 'mode', 'expected'),
    [
        (28, 'sequential', 28),
        (1, 'parallel', 1),
        # Parallel mode pins every example to exactly one core, always, so a
        # row labelled parallel had one core whether or not the run recorded
        # it. Reading that invariant is not the same as guessing from a date.
        (None, 'parallel', 1),
        # Sequential gets no such treatment: the count is nproc minus the
        # reserve, and both differ between boxes and between runs.
        (None, 'sequential', None),
        (None, None, None),
    ],
)
def test_cores_recovered_from_mode_only_where_the_mode_settles_it(
    cores: int | None, mode: str | None, expected: int | None
) -> None:
    assert cores_of(cores, mode) == expected


def test_the_eight_remeasured_examples_land_where_they_were_measured() -> None:
    """Measured on a 32-core workstation, sequential (28 cores) then parallel (1).

    The spread is the argument against scaling by the core count: the same 28
    cores were worth 0.9x to 15.2x depending only on the example. Two of the
    eight cross a tier boundary and six do not, and no function of the wall
    time and the core count separates them.
    """
    one_core = {
        'odnp_liquid_3': 41.9,
        'solid_effect_mas_steady': 26.1,
        'cross_effect_freq_scan_1': 26.5,
        'cross_effect_freq_scan_2': 27.1,
        'beam_contact_curve': 28.9,
        'scalar_dnp': 44.7,
        'novel_contact_curve': 115.9,
        'crosspol_powder_static_1': 627.5,
    }
    tiers = {name: effective_tier('PASS', w, None, 1)[0] for name, w in one_core.items()}

    assert tiers['novel_contact_curve'] == 'minutes'
    assert tiers['crosspol_powder_static_1'] == 'minutes'
    assert [n for n, t in tiers.items() if t == 'seconds'] == [
        'odnp_liquid_3',
        'solid_effect_mas_steady',
        'cross_effect_freq_scan_1',
        'cross_effect_freq_scan_2',
        'beam_contact_curve',
        'scalar_dnp',
    ]
