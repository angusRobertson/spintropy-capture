"""The one-off sweep's sizing rule: cores, memory and caps from two runtime rows.

``scripts/lib/oneoff_sizing.py`` decides how many cores both sides of an
example start at, how much memory each is sized for, and how long each may run.
Each test fails if its clause is dropped.

``TestSizes`` and ``TestBudgets`` carry the base cases of ``start_size`` and
``budget_of``:

* the size is ceil(1.25 x the larger peak / 5300 MB), on the ladder 1, 2, 4,
  8, 16, 32, 48, at least 1, and 4 with no peak on either side; a lower-bound
  peak counts as a measured one; a CPU floor lifts an example whose CPU time
  cannot fit its cap;
* a budget is the measured work at the new size times a margin, plus
  start-up, at least 15 minutes and at most the cap.

In each case there the rule's own clauses add nothing (both sides are measured,
or the other side has nothing to scale). The other classes pin the rule's own
clauses, one general rule for every example, most of them with rows copied from
``Validation/spintropy_runtimes.tsv`` and ``Validation/matlab_runtimes.tsv``
as a sweep left them. ``TestAPassKeepsItsOwnTime`` works one example's plan out
by hand, without leaning on the cases above.

``TestWhatAJobAsksFor`` pins what a job of the sweep asks SLURM for: a time
that lu48's MaxTime admits, and at the top rung the memory one lu48 node
holds. ``TestHowFarATimeoutEscalates`` pins how far a TIMEOUT side escalates:
every one does, no cap exceeds 86,400 s and a side's need is four times its
bound. The module under test is the repository's, or the copy that the
environment variable ``ONEOFF_SIZING_UNDER_TEST`` names, so that a new test can
be shown to fail on an older module.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))

#: The module under test: the repository's, or the copy a proof names (an
#: older one, or a mutant), loaded under the module's own name.
SIZING_UNDER_TEST = Path(os.environ.get('ONEOFF_SIZING_UNDER_TEST', str(ROOT / 'scripts' / 'lib' / 'oneoff_sizing.py')))
_spec = importlib.util.spec_from_file_location('oneoff_sizing', SIZING_UNDER_TEST)
assert _spec is not None and _spec.loader is not None
sizing = importlib.util.module_from_spec(_spec)
sys.modules['oneoff_sizing'] = sizing
_spec.loader.exec_module(sizing)

HOURS_CAP = sizing.CAPS['hours']
MINUTES_CAP = sizing.CAPS['minutes']
SECONDS_CAP = sizing.CAPS['seconds']
BOTH_SIDES = ('python', 'matlab')
# The most an lu48 job may run: MaxTime 7-00:00:00
SEVEN_DAYS_S = 7 * 24 * 3600
# What the sweep adds to a band for the job's time limit, 10 minutes, so that
# the job, not SLURM, records a timeout
JOB_SLACK_S = 600
# The longest cap the rule gives any side, one day
TOP_CAP = 86400


def row(**fields: object) -> dict[str, str]:
    """A runtime-table row with the given cells, as strings."""
    return {key: str(value) for key, value in fields.items()}


def pair(python: dict[str, str] | None = None, matlab: dict[str, str] | None = None) -> dict:
    """An example's two runtime rows, by side."""
    return {'python': python, 'matlab': matlab}


def both(cap: int) -> dict[str, int]:
    """The same cap for both sides."""
    return {'python': cap, 'matlab': cap}


# A side measured whole and small: one core, one CPU-second
SMALL = row(status='PASS', measured_s=2, cpu_s=1, peak_rss_mb=100, peak_source='cgroup', cores=1)

# extremes/fluoroisooctane.py: Python failed after 92.5 s; MATLAB ran the whole
# 12-hour cap at 4 cores without finishing
FLUOROISOOCTANE = pair(
    row(
        status='FAIL',
        measured_s=92.5,
        cpu_s=75.836,
        measured_tier='seconds',
        peak_rss_mb=4476.8,
        peak_source='cgroup',
        cores=4,
        measured_on='2026-10-18',
    ),
    row(
        status='TIMEOUT',
        measured_s=43200.6,
        cpu_s=126936.938,
        measured_tier='>=hours',
        peak_rss_mb=8401.2,
        peak_source='cgroup-lower-bound(timeout)',
        cores=4,
        measured_on='2026-10-19',
    ),
)

# nmr_liquids/inv_rec_strychnine.py: Python failed; MATLAB passed at 4 cores
# with a peak above one core
INV_REC_STRYCHNINE = pair(
    row(status='FAIL', measured_s=721.3, cpu_s=2284.316, peak_rss_mb=2260.9, peak_source='cgroup', cores=4),
    row(status='PASS', measured_s=175.4, cpu_s=246.434, peak_rss_mb=5640.2, peak_source='cgroup', cores=4),
)

# nmr_paramag/carb_anh/s166c_kuprov.py: both sides ran the 12-hour cap at 2 cores
S166C_KUPROV = pair(
    row(
        status='TIMEOUT',
        measured_s=43201.0,
        cpu_s=42952.603,
        peak_rss_mb=1010.9,
        peak_source='cgroup-lower-bound(timeout)',
        cores=2,
    ),
    row(
        status='TIMEOUT',
        measured_s=43200.5,
        cpu_s=78138.942,
        peak_rss_mb=8257.2,
        peak_source='cgroup-lower-bound(timeout)',
        cores=2,
    ),
)

# dnp_sol/steady_state/top_q_con_time_ensemble_b1_r.py: both sides passed on 8
# cores under a one-day cap, Python in 44,820.3 s, past its hours tier's 12 h
TOP_Q_CON_TIME = pair(
    row(
        status='PASS',
        measured_s=44820.3,
        compute_s=44818.547,
        cpu_s=345292.714,
        measured_tier='hours',
        declared_tier='hours',
        peak_rss_mb=663.7,
        peak_source='cgroup',
        cores=8,
        mode='oneoff',
        measured_on='2026-11-05',
    ),
    row(
        status='PASS',
        measured_s=39619.3,
        compute_s=39571.430,
        cpu_s=270634.606,
        measured_tier='hours',
        declared_tier='hours',
        peak_rss_mb=9060.8,
        peak_source='cgroup',
        cores=8,
        mode='oneoff',
        measured_on='2026-11-05',
    ),
)

# dnp_liq/jdnp/fig_1_exch_and_field_scan.py: Python ran the 12-hour cap at one
# core; MATLAB passed at one core in 27,137 s
FIG_1_EXCH = pair(
    row(
        status='TIMEOUT',
        measured_s=43200.3,
        cpu_s=42745.302,
        peak_rss_mb=471.3,
        peak_source='cgroup-lower-bound(timeout)',
        cores=1,
    ),
    row(status='PASS', measured_s=27136.6, cpu_s=26798.053, peak_rss_mb=3524.9, peak_source='cgroup', cores=1),
)

# dnp_liq/ccdnp/states_vs_tauc_main_text.py: both passed at one core, MATLAB in
# the minutes tier and Python in the seconds tier
STATES_VS_TAUC = pair(
    row(status='PASS', measured_s=85.8, cpu_s=78.972, peak_rss_mb=119.4, peak_source='cgroup', cores=1),
    row(status='PASS', measured_s=190.9, cpu_s=117.502, peak_rss_mb=3207.3, peak_source='cgroup', cores=1),
)


class TestSizes:
    """The memory class, the ladder, a lower-bound peak and the CPU floor."""

    def test_the_formula_turns_at_one_core_of_memory(self):
        # 1.25 x 4240 = 5300 exactly fits one core; one more MB needs two
        at_one_core = pair(row(status='PASS', peak_rss_mb=4240), SMALL)
        one_more = pair(row(status='PASS', peak_rss_mb=4241), SMALL)
        assert sizing.start_size(at_one_core, both(SECONDS_CAP)) == 1
        assert sizing.start_size(one_more, both(SECONDS_CAP)) == 2

    def test_counts_round_up_to_the_ladder(self):
        # 1.25 x 25000 / 5300 = 5.9, so 6 cores, which the ladder makes 8
        assert sizing.start_size(pair(row(status='PASS', peak_rss_mb=25000), SMALL), both(SECONDS_CAP)) == 8

    def test_the_larger_side_sizes_both(self):
        rows = pair(row(status='PASS', peak_rss_mb=100), row(status='PASS', peak_rss_mb=9000))
        assert sizing.start_size(rows, both(SECONDS_CAP)) == 4

    def test_no_peak_on_either_side_starts_at_four(self):
        assert sizing.start_size(pair(row(peak_rss_mb='-'), None), both(SECONDS_CAP)) == 4

    def test_a_lower_bound_counts_as_a_peak(self):
        bound = row(peak_rss_mb=500, peak_source='probe-lower-bound(unknown)')
        assert sizing.start_size(pair(bound, None), both(SECONDS_CAP)) == 1

    def test_the_cpu_floor_lifts_a_cpu_bound_example(self):
        # xix_q_con_time_ensemble_b1_r: 236,000 CPU-seconds cannot fit 12 h on
        # its memory class of 4; 6 cores can, which the ladder makes 8
        rows = pair(row(status='PASS', peak_rss_mb=9000, cpu_s=236000), SMALL)
        assert sizing.start_size(rows, both(HOURS_CAP)) == 8

    def test_the_top_of_the_ladder_holds(self):
        assert sizing.start_size(pair(row(status='PASS', peak_rss_mb=400000), SMALL), both(SECONDS_CAP)) == 48


class TestBudgets:
    """A margin times the measured work, under the cap."""

    def test_no_row_gets_the_cap(self):
        assert sizing.budget_of('python', None, 1, HOURS_CAP) == HOURS_CAP

    def test_a_timeout_row_gets_the_cap(self):
        timed_out = row(status='TIMEOUT', measured_s=3600, cpu_s=3600, measured_on='2026-10-10')
        assert sizing.budget_of('python', timed_out, 1, HOURS_CAP) == HOURS_CAP

    def test_fewer_cores_cannot_finish_the_cpu_time_sooner(self):
        # 28 cores did 28,000 CPU-seconds in 1,000 s; one core needs 28,000 s,
        # times 2 on a COSMOS row, plus 120 s of start-up, capped at 12 h
        fast = row(status='PASS', measured_s=1000, cpu_s=28000, measured_on='2026-10-10')
        assert sizing.budget_of('python', fast, 1, HOURS_CAP) == HOURS_CAP
        assert sizing.budget_of('python', fast, 4, HOURS_CAP) == 14400

    def test_a_row_from_the_earlier_machine_takes_the_wider_margin(self):
        # A row dated before the runs moved to COSMOS was measured on another machine
        earlier_machine = row(status='PASS', measured_s=1000, cpu_s=1000, measured_on='2026-07-30')
        cosmos = row(status='PASS', measured_s=1000, cpu_s=1000, measured_on='2026-10-10')
        assert sizing.budget_of('python', earlier_machine, 1, HOURS_CAP) == 3300
        assert sizing.budget_of('python', cosmos, 1, HOURS_CAP) == 2400

    def test_a_short_example_gets_fifteen_minutes(self):
        quick = row(status='PASS', measured_s=2, cpu_s=1, measured_on='2026-10-10')
        assert sizing.budget_of('matlab', quick, 1, SECONDS_CAP) == 900

    def test_a_sequential_row_without_cpu_time_gets_the_cap(self):
        unknown_cores = row(status='PASS', measured_s=100, cpu_s='-', mode='sequential', measured_on='2026-10-10')
        assert sizing.budget_of('python', unknown_cores, 1, HOURS_CAP) == HOURS_CAP

    def test_bands_hold_their_budgets(self):
        assert sizing.band_of(900) == 900
        assert sizing.band_of(901) == 3600
        assert sizing.band_of(43200) == 43200


class TestAFailRowsTimeSetsNothing:
    """A FAIL row's time is the time to a crash: no tier, cap, floor or budget."""

    def test_fluoroisooctane_gets_no_one_hour_matlab_cap(self):
        # Python's FAIL tier, seconds, must not give both sides 1 h
        assert sizing.example_tier(FLUOROISOOCTANE, 'hours') == 'hours'
        caps = sizing.side_caps(FLUOROISOOCTANE, HOURS_CAP)
        assert caps == {'python': HOURS_CAP, 'matlab': 86400}

    def test_fluoroisooctane_gets_no_48_core_start(self):
        # MATLAB's 126,937 CPU-seconds read against a 1-hour cap would ask for 36
        # cores, which the ladder makes 48. Four times MATLAB's bound over its
        # 24-hour cap is 6 cores, which the ladder makes 8
        caps = sizing.side_caps(FLUOROISOOCTANE, HOURS_CAP)
        assert sizing.start_size(FLUOROISOOCTANE, caps) == 8

    def test_a_fail_row_gives_no_tier(self):
        assert sizing.side_tier(FLUOROISOOCTANE['python']) is None
        assert sizing.example_tier(pair(FLUOROISOOCTANE['python'], None), 'minutes') == 'minutes'

    def test_a_fail_row_gives_no_need(self):
        # Nor does the other side's TIMEOUT: an estimate scales a PASS alone
        assert sizing.side_need_s('python', FLUOROISOOCTANE) == (None, 'none')

    def test_a_fail_row_gets_the_cap_as_its_budget(self):
        assert sizing.budget_of('python', FLUOROISOOCTANE['python'], 4, HOURS_CAP) == HOURS_CAP


class TestMemory:
    """A side's own PASS or TIMEOUT peak, else the other side's times the ratio."""

    def test_a_pass_peak_sizes_its_side_alone(self):
        memory = sizing.side_memory_mb('matlab', INV_REC_STRYCHNINE)
        assert memory == pytest.approx(1.25 * 5640.2)

    def test_a_side_without_a_pass_takes_the_other_peak_times_the_ratio(self):
        # Python failed: 1.25 x 1.838 x MATLAB's 5640.2 MB is 12,958 MB, three
        # cores, which the ladder makes 4; MATLAB's own peak alone gave 2
        memory = sizing.side_memory_mb('python', INV_REC_STRYCHNINE)
        assert memory == pytest.approx(1.25 * sizing.MEMORY_RATIO['python'] * 5640.2)
        assert sizing.start_size(INV_REC_STRYCHNINE, both(MINUTES_CAP)) == 4

    def test_the_ratio_scales_only_a_peak_above_one_core(self):
        below = pair(row(status='FAIL', peak_rss_mb=50), row(status='PASS', peak_rss_mb=4240))
        above = pair(row(status='FAIL', peak_rss_mb=50), row(status='PASS', peak_rss_mb=4300))
        assert sizing.side_memory_mb('python', below) == pytest.approx(1.25 * 50)
        assert sizing.side_memory_mb('python', above) == pytest.approx(1.25 * sizing.MEMORY_RATIO['python'] * 4300)

    def test_a_missing_side_is_sized_from_the_other(self):
        alone = pair(None, row(status='PASS', peak_rss_mb=10000))
        assert sizing.side_memory_mb('python', alone) == pytest.approx(1.25 * sizing.MEMORY_RATIO['python'] * 10000)

    def test_a_timeout_peak_sizes_as_measured(self):
        # s166c_kuprov: Python's own 1010.9 MB after 12 hours, not MATLAB's
        # 8257.2 MB times the ratio
        assert sizing.side_memory_mb('python', S166C_KUPROV) == pytest.approx(1.25 * 1010.9)


class TestNeedsAndCaps:
    """A side's cap from its own PASS or TIMEOUT, else from the other side's PASS."""

    def test_each_side_gets_its_own_tiers_cap(self):
        # MATLAB must not take Python's seconds cap, 1 h
        assert sizing.side_caps(STATES_VS_TAUC, SECONDS_CAP) == {'python': SECONDS_CAP, 'matlab': MINUTES_CAP}

    def test_a_timeout_moves_one_cap_up(self):
        def timed_out(wall: float, cpu: float = 10.0) -> dict[str, str]:
            return row(status='TIMEOUT', measured_s=wall, cpu_s=cpu, cores=1)

        assert sizing.timeout_cap(timed_out(3600.4)) == MINUTES_CAP
        assert sizing.timeout_cap(timed_out(10801.2, cpu=3000)) == HOURS_CAP
        assert sizing.timeout_cap(timed_out(43200.6, cpu=43000)) == TOP_CAP

    def test_a_timeout_without_cpu_time_still_moves_one_cap_up(self):
        # A ledger row from before the cgroup clock keeps its wall alone
        no_cpu = row(status='TIMEOUT', measured_s=10800.6, cpu_s='-', cores=1)
        assert sizing.side_need_s('python', pair(no_cpu, None)) == (None, 'timeout')
        assert sizing.side_cap('python', pair(no_cpu, None), MINUTES_CAP) == HOURS_CAP

    def test_a_timeouts_bound_promoted_sets_its_least_cap(self):
        # A budget TIMEOUT at 900 s whose CPU time already reached the hours tier
        early = row(status='TIMEOUT', measured_s=900.4, cpu_s=50000, cores=64)
        assert sizing.timeout_cap(early) == HOURS_CAP

    def test_a_timeout_side_needs_four_times_its_bound(self):
        # fig_1_exch_and_field_scan: four times 42,745.3 is 170,981.2, more than
        # 4.607 x MATLAB's 26,798.1, 123,458.6; so 2 cores at a 24-hour cap
        need, basis = sizing.side_need_s('python', FIG_1_EXCH)
        assert basis == 'timeout'
        assert need == pytest.approx(4 * 42745.302)
        caps = sizing.side_caps(FIG_1_EXCH, HOURS_CAP)
        assert caps == {'python': TOP_CAP, 'matlab': HOURS_CAP}
        assert sizing.start_size(FIG_1_EXCH, caps) == 2

    def test_a_timeout_side_needs_the_estimate_when_that_is_larger(self):
        # The same MATLAB PASS beside a Python TIMEOUT at a 3-hour budget: four
        # times 10,000 is less than 4.607 x 26,798.1
        early = row(status='TIMEOUT', measured_s=10800.6, cpu_s=10000, peak_rss_mb=471.3, cores=1)
        need, basis = sizing.side_need_s('python', pair(early, FIG_1_EXCH['matlab']))
        assert basis == 'timeout'
        assert need == pytest.approx(sizing.TIME_RATIO['python'] * 26798.053)

    def test_a_timeout_side_without_an_estimate_needs_four_times_its_bound(self):
        need, basis = sizing.side_need_s('python', S166C_KUPROV)
        assert (need, basis) == (pytest.approx(4 * 42952.603), 'timeout')

    def test_an_estimate_sets_the_cap_at_least_the_examples(self):
        # hmqc_strychnine's MATLAB PASS: 4.607 x 1229.0 CPU-seconds is the
        # hours tier, where the example's own tier is minutes
        rows = pair(row(status='FAIL', measured_s=116.5, cpu_s=811.62, cores=8), SMALL | {'cpu_s': '1229.036'})
        assert sizing.side_cap('python', rows, MINUTES_CAP) == HOURS_CAP
        tiny = pair(row(status='FAIL', cpu_s=5), SMALL)
        assert sizing.side_cap('python', tiny, MINUTES_CAP) == MINUTES_CAP

    def test_an_estimate_lifts_the_cpu_floor(self):
        # 4.607 x 100,000 CPU-seconds cannot fit 12 h on fewer than 11 cores
        rows = pair(row(status='FAIL', cpu_s=5), row(status='PASS', cpu_s=100000, peak_rss_mb=100))
        caps = sizing.side_caps(rows, HOURS_CAP)
        assert caps['python'] == HOURS_CAP
        assert sizing.start_size(rows, caps) == 16

    def test_a_cap_exceeds_twelve_hours_only_beyond_the_top_rung_or_after_twelve_hours_of_running(self):
        # 48 cores hold 2,073,600 CPU-seconds in 12 h; an estimate of more
        # needs a longer cap, and one of less does not
        fits = pair(row(status='FAIL'), row(status='PASS', cpu_s=2000000 / sizing.TIME_RATIO['python']))
        beyond = pair(row(status='FAIL'), row(status='PASS', cpu_s=3000000 / sizing.TIME_RATIO['python']))
        assert sizing.side_cap('python', fits, HOURS_CAP) == HOURS_CAP
        assert sizing.side_cap('python', beyond, HOURS_CAP) == TOP_CAP
        assert sizing.side_cap('matlab', FLUOROISOOCTANE, HOURS_CAP) == TOP_CAP
        # And a PASS whose wall ran past 12 h
        assert sizing.side_cap('python', TOP_Q_CON_TIME, HOURS_CAP) == TOP_CAP

    def test_a_pass_past_its_tiers_cap_keeps_a_cap_and_the_cores_that_held_its_wall(self):
        # top_q_con_time_ensemble_b1_r's Python side passed in 44,820.3 s on
        # 8 cores, under a one-day cap; its tier's 12 h alone would kill it
        # sooner than it passed
        caps = sizing.side_caps(TOP_Q_CON_TIME, HOURS_CAP)
        assert caps['python'] == TOP_CAP
        size = sizing.start_size(TOP_Q_CON_TIME, caps)
        assert sizing.budget_of('python', TOP_Q_CON_TIME['python'], size, caps['python']) >= 44820.3
        # A PASS on 16 cores whose need fits 8 at the longer cap keeps its 16:
        # fewer cores were never measured to hold its wall
        wide = pair(
            row(status='PASS', measured_s=50000, cpu_s=400000, peak_rss_mb=1000, peak_source='cgroup', cores=16), SMALL
        )
        wide_caps = sizing.side_caps(wide, HOURS_CAP)
        assert wide_caps['python'] == TOP_CAP
        assert sizing.start_size(wide, wide_caps) == 16
        # A PASS inside its tier's cap keeps that cap, and its cores set nothing:
        # two of its 16 cores were busy, and two hold its CPU time in the cap
        inside = pair(
            row(status='PASS', measured_s=40000, cpu_s=80000, peak_rss_mb=663.7, peak_source='cgroup', cores=16),
            SMALL,
        )
        inside_caps = sizing.side_caps(inside, HOURS_CAP)
        assert inside_caps['python'] == HOURS_CAP
        assert sizing.start_size(inside, inside_caps) == 2

    def test_a_pass_past_its_tiers_cap_takes_the_next_cap_that_holds_its_wall(self):
        # A seconds-tier PASS whose wall ran 5,000 s gets 3 h, the cap that
        # holds it, not the top
        long_wait = pair(row(status='PASS', measured_s=5000, cpu_s=30, peak_rss_mb=100, cores=1), SMALL)
        assert sizing.side_caps(long_wait, SECONDS_CAP)['python'] == MINUTES_CAP

    def test_a_long_matlab_pass_below_eight_cores_starts_at_eight(self):
        # A MATLAB side that passed past its tier's cap is as long a side as
        # one that timed out, and its pool scales
        for cores, cpu in ((1, 49000), (2, 60000)):
            long_matlab = pair(SMALL, row(status='PASS', measured_s=50000, cpu_s=cpu, peak_rss_mb=100, cores=cores))
            assert sizing.start_size(long_matlab, sizing.side_caps(long_matlab, HOURS_CAP)) == 8, cores

    def test_a_matlab_side_that_timed_out_starts_at_eight_at_least(self):
        # Its row's cores set the plan below 8, and its pool scales, so it goes to 8
        def timed_out(cores):
            return row(status='TIMEOUT', measured_s=3600, cpu_s=3600, peak_rss_mb=100, cores=cores)

        for cores, expected in ((1, 8), (2, 8), (4, 8), (8, 8), (16, 16)):
            assert sizing.start_size(pair(SMALL, timed_out(cores)), both(HOURS_CAP)) == expected, cores
        # A Python side that timed out keeps its own cores: the ruling is about MATLAB's pool
        assert sizing.start_size(pair(timed_out(4), SMALL), both(HOURS_CAP)) == 4

    def test_an_example_planned_at_two_cores_for_matlabs_need_starts_at_eight(self):
        # Two cores give MATLAB one pool worker (create.m's parpool(c,ncores-1)), and its pool
        # scales, so a need of more than one core's time over the cap starts at 8
        two_cores_of_need = pair(
            row(status='PASS', cpu_s=1, peak_rss_mb=100), row(status='PASS', cpu_s=1.5 * SECONDS_CAP, peak_rss_mb=100)
        )
        assert sizing.start_size(two_cores_of_need, both(SECONDS_CAP)) == 8
        # An example already planned above 2 for its memory is not moved by that need
        roomy = pair(
            row(status='PASS', cpu_s=1, peak_rss_mb=3 * sizing.MB_PER_CORE),
            row(status='PASS', cpu_s=1.5 * SECONDS_CAP, peak_rss_mb=100),
        )
        assert sizing.start_size(roomy, both(SECONDS_CAP)) == 4
        # Python's two cores are two workers, so the same need there stays at 2
        python_need = pair(
            row(status='PASS', cpu_s=1.5 * SECONDS_CAP, peak_rss_mb=100), row(status='PASS', cpu_s=1, peak_rss_mb=100)
        )
        assert sizing.start_size(python_need, both(SECONDS_CAP)) == 2
        # And a MATLAB need of one core's time is not moved
        one_core = pair(
            row(status='PASS', cpu_s=1, peak_rss_mb=100), row(status='PASS', cpu_s=0.5 * SECONDS_CAP, peak_rss_mb=100)
        )
        assert sizing.start_size(one_core, both(SECONDS_CAP)) == 1

    def test_a_timeout_side_never_starts_with_fewer_cores(self):
        # s166c_kuprov: four times each bound fits its 24-hour cap on 2 and 4
        # cores, more than the 2 memory asks for and the 2 both timed out at,
        # and a MATLAB side that timed out goes from 4 to 8
        caps = sizing.side_caps(S166C_KUPROV, HOURS_CAP)
        assert sizing.start_size(S166C_KUPROV, caps) == 8
        # A side whose need fits fewer cores keeps the 32 it timed out at
        wide = pair(row(status='TIMEOUT', measured_s=43200.5, cpu_s=1000, peak_rss_mb=100, cores=32), SMALL)
        assert sizing.start_size(wide, sizing.side_caps(wide, HOURS_CAP)) == 32


class TestTiers:
    """A tier from a PASS, or from a TIMEOUT's bound promoted, and nothing else."""

    def test_a_pass_gives_its_own_tier(self):
        assert sizing.side_tier(STATES_VS_TAUC['matlab']) == 'minutes'

    def test_a_timeout_gives_its_bound_promoted(self):
        assert sizing.side_tier(row(status='TIMEOUT', cpu_s=500)) == 'hours'
        assert sizing.side_tier(row(status='TIMEOUT', cpu_s=50)) == 'minutes'

    def test_the_slower_side_sets_the_examples_tier(self):
        assert sizing.example_tier(STATES_VS_TAUC) == 'minutes'

    def test_with_no_time_the_declared_tier_then_unknown(self):
        assert sizing.example_tier(pair(None, None), 'hours') == 'hours'
        assert sizing.example_tier(pair(None, None)) == 'unknown'


class TestEscalation:
    """CAPPED at the top rung is final, and which sides run again when the example moves up."""

    def test_capped_at_the_top_rung_is_final(self):
        assert sizing.capped_is_final(48)
        assert not sizing.capped_is_final(32)
        assert sizing.next_rung(32) == 48
        assert sizing.next_rung(48) == 48

    def test_a_pass_runs_again_when_the_example_moves_up(self):
        assert sizing.reruns_when_moved_up('PASS', 8)

    def test_a_one_core_timeout_runs_again_and_a_wider_one_does_not(self):
        assert sizing.reruns_when_moved_up('TIMEOUT', 1)
        assert not sizing.reruns_when_moved_up('TIMEOUT', 4)

    def test_a_fail_keeps_its_verdict(self):
        assert not sizing.reruns_when_moved_up('FAIL', 1)


class TestHowFarATimeoutEscalates:
    """Every TIMEOUT side escalates, no cap exceeds 86,400 s, and a side's need
    is four times its bound."""

    def test_the_ladder_stops_at_one_day(self):
        assert sizing.CAP_LADDER == (SECONDS_CAP, MINUTES_CAP, HOURS_CAP, TOP_CAP)
        assert max(sizing.BANDS) == TOP_CAP

    def test_no_need_lifts_a_cap_above_one_day(self):
        # A billion CPU-seconds is more than 48 cores do in a day, and gets a day
        huge = pair(row(status='FAIL'), row(status='PASS', cpu_s=1e9))
        assert sizing.side_cap('python', huge, HOURS_CAP) == TOP_CAP
        assert sizing.band_of(sizing.side_cap('python', huge, HOURS_CAP)) == TOP_CAP

    def test_a_side_that_ran_the_whole_day_keeps_it_and_gets_more_cores(self):
        # Four times 170,000 CPU-seconds over a day is 7.9 cores, the ladder's 8
        day = row(status='TIMEOUT', measured_s=86400.9, cpu_s=170000, peak_rss_mb=900, cores=2)
        caps = sizing.side_caps(pair(None, day), HOURS_CAP)
        assert caps['matlab'] == TOP_CAP
        assert sizing.start_size(pair(None, day), caps) == 8


class TestWhatAJobAsksFor:
    """Every cap's job fits lu48's MaxTime, a TIMEOUT that stopped short of a
    cap did not run to it, and the top rung asks for what one lu48 node holds."""

    def test_every_caps_job_fits_lu48s_max_time(self):
        # A longer request is accepted, and then pends for good
        for cap in sizing.CAP_LADDER:
            assert sizing.band_of(cap) == cap
            assert sizing.band_of(cap) + JOB_SLACK_S <= SEVEN_DAYS_S, cap
        assert sizing.CAP_LADDER[-1] == TOP_CAP

    def test_a_budgets_timeout_short_of_a_cap_did_not_run_to_it(self):
        # A TIMEOUT at a 42,900 s budget, 300 s short of the 12-hour cap: the
        # next cap is that cap, not 24 hours
        early = row(status='TIMEOUT', measured_s=42900.4, cpu_s=42000, cores=1)
        assert sizing.ran_to_cap(42900.4) == MINUTES_CAP
        assert sizing.timeout_cap(early) == HOURS_CAP

    def test_a_wall_a_few_seconds_short_of_a_cap_ran_to_it(self):
        assert sizing.ran_to_cap(43197.0) == HOURS_CAP
        assert sizing.ran_to_cap(43200.3) == HOURS_CAP

    def test_the_top_rung_asks_for_what_a_node_holds(self):
        # 238 GiB, 243,712 MiB: 238.3 to 239.0 GiB were measured available
        top = sizing.LADDER[-1]
        assert sizing.mb_per_core(top) == 5077
        assert top * sizing.mb_per_core(top) <= 238 * 1024
        assert [sizing.mb_per_core(cores) for cores in sizing.LADDER[:-1]] == [5300] * (len(sizing.LADDER) - 1)


def plan_of(rows: dict) -> tuple[str, dict[str, int], int, dict[str, int]]:
    """The example's tier, each side's cap, the start size and each side's
    budget, called as the module's docstring says the sweep calls it, with the
    declared tier the selector reads from the rows."""
    declared = next(
        (
            tier
            for tier in ((rows[side] or {}).get('declared_tier') for side in BOTH_SIDES)
            if tier not in (None, '', '-')
        ),
        None,
    )
    tier = sizing.example_tier(rows, declared)
    caps = sizing.side_caps(rows, sizing.CAPS[tier])
    size = sizing.start_size(rows, caps)
    budgets = {side: sizing.budget_of(side, rows[side], size, caps[side]) for side in BOTH_SIDES}
    return tier, caps, size, budgets


# nmr_spen/psycosy_acrolein.py, declared hours: Python failed after 16.8 s;
# MATLAB passed at one core in 12,690.5 s
PSYCOSY_ACROLEIN = pair(
    row(
        status='FAIL',
        measured_s=16.8,
        compute_s=9.824,
        cpu_s=2.476,
        measured_tier='seconds',
        declared_tier='hours',
        peak_rss_mb=110.9,
        peak_source='cgroup',
        cores=1,
        mode='oneoff',
        measured_on='2026-10-18',
    ),
    row(
        status='PASS',
        measured_s=12690.5,
        compute_s=12609.636,
        cpu_s=11798.275,
        measured_tier='hours',
        declared_tier='hours',
        peak_rss_mb=4126.7,
        peak_source='cgroup',
        cores=1,
        mode='oneoff',
        measured_on='2026-10-19',
    ),
)


class TestAPassKeepsItsOwnTime:
    """One example's plan, worked out by hand from the rule."""

    def test_psycosy_acrolein_matlab_gets_the_hours_it_passed_in(self):
        # Python's FAIL tier, seconds, must not give a 1-hour cap to a MATLAB
        # side that passed in 3.5 hours. By hand: MATLAB's 11,798.3
        # CPU-seconds are the hours tier, 43,200 s. Python, with no PASS, is
        # estimated at 4.607 x 11,798.275 = 54,354.6 CPU-seconds, the hours
        # tier too, which needs 2 cores in 43,200 s; both peaks fit one core.
        # MATLAB's budget at 2 cores: 2 x max(12,690.5, 11,798.3 / 2) + 300 s
        # of start-up = 25,681 s, up to the next 300 s, 25,800 s. Python's
        # FAIL sets no budget, so it gets its cap.
        assert plan_of(PSYCOSY_ACROLEIN) == (
            'hours',
            {'python': HOURS_CAP, 'matlab': HOURS_CAP},
            2,
            {'python': HOURS_CAP, 'matlab': 25800},
        )
