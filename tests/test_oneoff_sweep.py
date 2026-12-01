"""The one-off sweep's rules: sizes, time budgets, retries, and when a pair is settled.

``scripts/oneoff_sweep.py`` decides, for every example of the corpus, how many
cores both sides get, how long each may run, and what a finished attempt means
for the next one. Each test fails if its rule is dropped. How an example is
sized from its two runtime rows is ``scripts/lib/oneoff_sizing.py``'s, pinned
by ``test_oneoff_sizing.py``; these tests pin how the sweep uses it. These
are the rules of its sizes and retries:

* a CAPPED side moves both sides a rung up, and CAPPED at 48 is final;
* a TIMEOUT below the side's cap is retried once at the cap;
* each side has a cap of its own, and when another side's CAPPED moves the
  example up, a FAIL and a TIMEOUT at its cap on more cores than one keep
  their verdicts;
* the top rung asks for what one lu48 node holds, about 238 GiB;
* a band and its job's time hold every cap the rule can give.

These are the rules of its records, its recovery and its jobs:

* a HARNESS or LOST attempt is retried once, and given up after two;
* rows are written only when both sides have settled;
* a task cancelled before it started is CANCELLED, which sacct reports only
  under its array's id, and never LOST;
* the checkout is checked before anything is staged or recorded;
* after a halt, `start` notes the finished tasks the person judged, and the
  next relay run records those without the breaker and discards one whose
  fragment was deleted. Running tasks, and a resume after a plain stop, are
  weighed as usual;
* a second sweep cannot start beside a live one, a whole-node sweep included,
  nor a halted one restart, nor a resume run beside a queued relay or another
  sweep's jobs;
* every array keeps off the nodes the sweep excludes (cn182, which cannot
  start MATLAB's SPMD);
* a runtime table that cannot be rebuilt from its ledger halts the sweep, and
  is rebuilt after the resume;
* attempts.tsv keeps when each job started, and the checkout it started on.

One is of its tier lists: each example is listed in its own tier alone, a tier
that matches nothing is empty, and any other failure to select a tier stops
the sweep.

These are the rules of the GPU arm and of the options beside it, pinned by the
classes at the end:

* a GPU sweep (`start --device gpu`) runs the same plan on a GPU partition,
  the one named or the host profile's, recorded when it starts; one GPU a job,
  at most MAX_GPU_JOBS tasks at once; and a CPU sweep's arrays, relay, conf
  and plan are what they were;
* `--account` is recorded, and named on every array and every relay run;
* it writes under ValidationGPU/, never Validation/, and its runtime tables go
  there too, through the variables the two builders read;
* `--include-infeasible` runs the held-out examples that `--examples` names,
  and `--force-gpu` names the examples whose Python side forces the GPU;
* what each job saw of the card is kept in RUNDIR/gpu.tsv, and attempts.tsv
  keeps its columns;
* `--sizes` gives the examples it names their cores and their cap, and their
  jobs ask for that cap itself;
* the relay keeps what each job said of its parallel pools in RUNDIR/pool.tsv,
  and nothing of a verdict reads it;
* at most 900 of the sweep's CPUs and 270 of its jobs are in flight;
* `start` with SPINTROPY_REPO set records that repository and the harness's
  own commit, and the relay then watches that repository's src/, not the
  harness's, whatever its own environment says; `plan` and `start` refuse a
  path that is not the root of a repository with a commit and a src/, and, in
  the published layout where the harness's src is a link into the package
  checkout, a link while the variable is unset or names the harness, and a
  link that leads to another checkout's src/ than the one named; and with the
  variable unset or empty, in a harness whose src/ is a directory of its own,
  the conf and every git command are what they were;
* `start` refuses, before it writes anything or moves any capture, a sweep
  that no SLURM account would reach submit.sh for (none named or recorded, and
  no HOST_SLURM_ACCOUNT in the environment or the host file), and fails when
  submit.sh refuses the relay anyway. Every other test runs with an account in
  the environment (an_account_the_host_layer_finds).

These are the rules of a sweep of one side, `--sides python` or `--sides
matlab`, pinned by the last classes, which drive `start`, the relay and
`status` against a scripted queue (ScriptedSweep):

* `plan` counts and prices the runs of that side and none of the other's;
* `start` records the side as the last line of the conf, and the relay and
  `status` read it there: only that side is submitted, an example is done when
  that side has a verdict or is given up, its one row goes to that side's
  ledger and only that side's runtime table is rebuilt, which the real builder
  shows on a table of its own;
* nothing under the output root is moved or rewritten from `start` to the end,
  and where a sweep of both sides would move the captures aside, a sweep of
  one side is refused before anything is written or moved, unless it keeps
  them;
* the example starts at the size the rule gives from both sides' rows, a
  CAPPED side moves up alone, a rung at a time, and is final at the top, and
  `plan`, `start`, the relay and `status` say where that leaves the side
  beside the other side's standing row;
* a sweep with no MATLAB side reads no mirror and stages no template, and one
  with a MATLAB side does both; either halts on a change under src/;
* a resume takes the side from the conf and refuses another choice, `both`
  included; `--force-gpu` is refused with the MATLAB side alone; and a conf
  whose SIDES names no side submits nothing and is counted as a failed run;
* `--sides both`, and no --sides, is the sweep of both sides as it was
  (TestASweepOfBothSidesIsWhatItWas).

It also pins ``scripts/run_capped.py``'s reader of the job's memory-limit
events, which tells a job's own ceiling from node-wide reclaim on a shared
node.

The script under test is the repository's, or the copy that the environment
variable ``ONEOFF_SWEEP_UNDER_TEST`` names (HEAD's, or a mutant), so that a
new test can be shown to fail on the old script.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
# The sizing module, for a copy of the script that does not sit beside it
sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))

import run_capped  # noqa: E402

#: The script under test: the repository's, or the copy a proof names (HEAD's,
#: or a mutant).
SWEEP_UNDER_TEST = Path(os.environ.get('ONEOFF_SWEEP_UNDER_TEST', str(ROOT / 'scripts' / 'oneoff_sweep.py')))


def load_sweep(path: Path, name: str) -> types.ModuleType:
    """The sweep script at this path, as a module of this name. It is
    registered before it runs, because dataclasses looks PlanRow's module up in
    sys.modules."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sweep = load_sweep(SWEEP_UNDER_TEST, 'oneoff_sweep')

HOURS_CAP = sweep.CAPS['hours']
MINUTES_CAP = sweep.CAPS['minutes']
SECONDS_CAP = sweep.CAPS['seconds']
# What one lu48 node holds for a job: 238 GiB (238.3 to 239.0 GiB measured
# available), in MiB
NODE_HOLDS_MIB = 238 * 1024
# lu48's MaxTime, 7-00:00:00, in seconds
LU48_MAX_TIME_S = 7 * 24 * 3600
# What the command line gives `start` for each of these options when it is not named: the sweep that every
# test naming none of them starts
NEW_START_DEFAULTS = {
    'include_infeasible': False,
    'sizes': None,
    'device': 'cpu',
    'force_gpu': None,
    'account': None,
    'gpu_partition': None,
    'tag': None,
    'sides': None,
}


@pytest.fixture(autouse=True)
def an_account_the_host_layer_finds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test runs as on a host whose environment names a SLURM account,
    so that `start` goes past its check for one, whatever this machine's own
    scripts/host.conf holds; the tests of a host with none unset it. Every test
    also starts with SPINTROPY_REPO unset, as a reader's shell may export it
    (the setup does), and the tests that need it set it themselves."""
    monkeypatch.setenv('HOST_SLURM_ACCOUNT', 'test-account-of-the-host')
    monkeypatch.delenv('SPINTROPY_REPO', raising=False)


def row(**fields: object) -> dict[str, str]:
    """A runtime-table row with the given cells, as strings."""
    return {key: str(value) for key, value in fields.items()}


def attempt(side: str, status: str, cores: int, timeout_s: int = 900, task: str = '1_0') -> dict[str, str]:
    """An attempts.tsv row."""
    return row(
        task=task,
        side=side,
        example='a/b.py',
        stage='1-python-seconds',
        attempt=1,
        cores=cores,
        timeout_s=timeout_s,
        status=status,
        resolved='-',
        row=f'{status}|a/b.py|0|1.0|{timeout_s}|1.0|-|1|cgroup|oneoff|-|{cores}|cpu',
    )


def seconds_of(hms: str) -> int:
    """sbatch's H:MM:SS, in seconds."""
    hours, minutes, seconds = (int(part) for part in hms.split(':'))
    return 3600 * hours + 60 * minutes + seconds


class TestAttempts:
    """A TIMEOUT below the cap is retried at it, a CAPPED side moves both sides
    a rung up, and a harness failure is retried once."""

    def test_capped_moves_both_sides_a_rung_up(self):
        history = [attempt('python', 'PASS', 1), attempt('matlab', 'CAPPED', 1)]
        assert sweep.example_size(1, history) == 2
        # the Python PASS at one core no longer settles its side
        assert sweep.side_state([history[0]], 2, SECONDS_CAP)[0] == 'owed'

    def test_capped_at_the_top_is_final(self):
        assert sweep.example_size(48, [attempt('matlab', 'CAPPED', 48)]) == 48
        assert sweep.side_state([attempt('matlab', 'CAPPED', 48)], 48, SECONDS_CAP)[0] == 'final'

    def test_the_order_of_the_records_does_not_matter(self):
        history = [attempt('matlab', 'CAPPED', 2), attempt('matlab', 'CAPPED', 1)]
        assert sweep.example_size(1, history) == 4

    def test_a_timeout_below_the_cap_is_retried_at_the_cap(self):
        state, _, budget = sweep.side_state([attempt('python', 'TIMEOUT', 1, 900)], 1, SECONDS_CAP)
        assert (state, budget) == ('retry-cap', SECONDS_CAP)

    def test_a_timeout_at_the_cap_is_final(self):
        assert sweep.side_state([attempt('python', 'TIMEOUT', 1, SECONDS_CAP)], 1, SECONDS_CAP)[0] == 'final'

    def test_one_harness_failure_is_retried_and_two_are_given_up(self):
        once = [attempt('matlab', 'HARNESS', 1)]
        twice = once + [attempt('matlab', 'LOST', 1, task='2_0')]
        assert sweep.side_state(once, 1, SECONDS_CAP)[0] == 'retry'
        assert sweep.side_state(twice, 1, SECONDS_CAP)[0] == 'gaveup'

    def test_harness_failures_stop_a_retry_at_the_cap_too(self):
        history = [
            attempt('python', 'TIMEOUT', 1, 900),
            attempt('python', 'HARNESS', 1, SECONDS_CAP, task='2_0'),
            attempt('python', 'HARNESS', 1, SECONDS_CAP, task='3_0'),
        ]
        assert sweep.side_state(history, 1, SECONDS_CAP)[0] == 'gaveup'

    def test_nopair_is_final_at_any_size(self):
        assert sweep.side_state([attempt('matlab', 'NOPAIR', 1)], 4, SECONDS_CAP)[0] == 'final'


class TestAMoveUpKeepsSomeVerdicts:
    """When the other side's CAPPED moves the example up, a FAIL and a TIMEOUT
    at its cap on more cores than one keep their verdicts; a
    PASS, a TIMEOUT at one core, a TIMEOUT below its cap and a CAPPED run
    again at the new size."""

    def test_a_fail_keeps_its_verdict(self):
        failed = attempt('matlab', 'FAIL', 16)
        assert sweep.side_state([failed], 32, HOURS_CAP) == ('final', failed, 0)

    def test_a_timeout_at_its_cap_on_more_cores_keeps_its_verdict(self):
        timed_out = attempt('python', 'TIMEOUT', 4, HOURS_CAP)
        assert sweep.side_state([timed_out], 8, HOURS_CAP) == ('final', timed_out, 0)

    def test_a_timeout_at_one_core_runs_again(self):
        assert sweep.side_state([attempt('python', 'TIMEOUT', 1, HOURS_CAP)], 2, HOURS_CAP)[0] == 'owed'

    def test_a_timeout_below_its_cap_runs_again(self):
        assert sweep.side_state([attempt('python', 'TIMEOUT', 4, 900)], 8, HOURS_CAP)[0] == 'owed'

    def test_a_pass_runs_again(self):
        assert sweep.side_state([attempt('python', 'PASS', 4)], 8, HOURS_CAP)[0] == 'owed'

    def test_the_last_verdict_below_decides(self):
        # A PASS at 1 ran again at 2 and failed there; the move to 4 keeps the FAIL
        history = [attempt('python', 'PASS', 1), attempt('python', 'FAIL', 2, task='2_0')]
        assert sweep.side_state(history, 4, HOURS_CAP) == ('final', history[1], 0)
        # A FAIL followed by a PASS at a larger size runs again
        assert sweep.side_state(history[::-1], 4, HOURS_CAP)[0] == 'owed'

    def test_a_kept_fail_settles_the_pair_beside_the_moved_side(self, tmp_path: Path):
        plan = {
            'example': 'a/b.py',
            'tier': 'hours',
            'size': 16,
            'budget_python': HOURS_CAP,
            'budget_matlab': HOURS_CAP,
            'cap_python': HOURS_CAP,
            'cap_matlab': HOURS_CAP,
        }
        sweep.append_tsv(tmp_path / 'plan.tsv', tuple(plan), [row(**plan)])
        sweep.append_tsv(
            tmp_path / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'CAPPED', 16), attempt('matlab', 'FAIL', 16, HOURS_CAP, task='2_0')],
        )
        # Python runs again at 32; MATLAB's FAIL at 16 is not run again
        state = sweep.assess(tmp_path)
        assert [(task['side'], task['cores']) for task in state['owed']] == [('python', 32)]


class TestSettling:
    """Rows reach the ledgers only when both sides have settled."""

    @pytest.fixture
    def rundir(self, tmp_path: Path) -> Path:
        sweep.append_tsv(
            tmp_path / 'plan.tsv',
            ('example', 'tier', 'size', 'budget_python', 'budget_matlab'),
            [{'example': 'a/b.py', 'tier': 'seconds', 'size': 1, 'budget_python': 900, 'budget_matlab': 900}],
        )
        return tmp_path

    def test_one_side_alone_writes_nothing(self, rundir: Path):
        sweep.append_tsv(rundir / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('python', 'PASS', 1)])
        state = sweep.assess(rundir)
        assert state['ready'] == []
        assert [(task['side'], task['cores']) for task in state['owed']] == [('matlab', 1)]

    def test_both_sides_settled_write_both_rows(self, rundir: Path):
        sweep.append_tsv(
            rundir / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'PASS', 1), attempt('matlab', 'FAIL', 1, task='2_0')],
        )
        state = sweep.assess(rundir)
        assert sorted(item['side'] for item in state['ready']) == ['matlab', 'python']
        sweep.write_rows(rundir, state['ready'], tables=False)
        assert sweep.assess(rundir)['ready'] == []
        assert (rundir / '1-python-seconds' / 'results.txt').read_text().startswith('PASS|a/b.py|')

    def test_a_capped_side_reruns_both_at_the_next_size(self, rundir: Path):
        sweep.append_tsv(
            rundir / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'PASS', 1), attempt('matlab', 'CAPPED', 1, task='2_0')],
        )
        state = sweep.assess(rundir)
        assert state['ready'] == []
        assert sorted((task['side'], task['cores']) for task in state['owed']) == [('matlab', 2), ('python', 2)]
        # a size the plan did not budget for gets the cap
        assert {task['timeout_s'] for task in state['owed']} == {SECONDS_CAP}


# Both sides passed at one core, Python in the seconds tier and MATLAB in the
# minutes tier (dnp_liq/ccdnp/states_vs_tauc_main_text.py)
STATES_VS_TAUC = {
    'python': row(status='PASS', measured_s=85.8, cpu_s=78.972, peak_rss_mb=119.4, cores=1, measured_on='2026-10-18'),
    'matlab': row(
        status='PASS', measured_s=190.9, cpu_s=117.502, peak_rss_mb=3207.3, cores=1, measured_on='2026-10-18'
    ),
}
# Python passed in the seconds tier; MATLAB ran the whole 12-hour cap at one
# core without finishing
TWELVE_HOUR_TIMEOUT = {
    'python': row(status='PASS', measured_s=40.0, cpu_s=38.0, peak_rss_mb=200.0, cores=1, measured_on='2026-10-18'),
    'matlab': row(status='TIMEOUT', measured_s=43200.6, cpu_s=42800.0, peak_rss_mb=900.0, cores=1),
}


class TestEachSideHasItsOwnCap:
    """The plan gives each side the cap the sizing rule gives it, `plan` prints
    it, `start` records it, and the relay retries and settles each side
    against its own."""

    def plan(self, monkeypatch: pytest.MonkeyPatch, rows: dict[str, dict[str, str]], tier: str) -> list:
        """The plan of one example, a/b.py, selected in this tier, with these rows."""
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
        lists = {name: (['a/b.py'] if name == tier else []) for name in sweep.TIERS}
        return sweep.plan_rows(lists)

    def test_a_slower_matlab_side_gets_its_own_tiers_cap(self, monkeypatch: pytest.MonkeyPatch):
        # MATLAB must not take Python's seconds cap, 1 hour
        [planned] = self.plan(monkeypatch, STATES_VS_TAUC, 'seconds')
        assert planned.caps == {'python': SECONDS_CAP, 'matlab': MINUTES_CAP}
        assert planned.budget['matlab'] <= MINUTES_CAP

    def test_a_twelve_hour_timeout_gets_a_longer_cap_and_band(self, monkeypatch: pytest.MonkeyPatch):
        # MATLAB must not take the seconds tier's hour from Python's PASS
        [planned] = self.plan(monkeypatch, TWELVE_HOUR_TIMEOUT, 'seconds')
        assert planned.caps == {'python': SECONDS_CAP, 'matlab': 86400}
        assert planned.budget['matlab'] == 86400
        assert sweep.band_of(planned.budget['matlab']) == 86400

    def test_a_side_that_ran_the_whole_day_keeps_it_and_gets_more_cores(self, monkeypatch: pytest.MonkeyPatch):
        # No cap exceeds a day: four times 170,000 CPU-seconds is 8 cores on
        # the ladder
        whole_day = row(status='TIMEOUT', measured_s=86400.6, cpu_s=170000.0, peak_rss_mb=900.0, cores=2)
        [planned] = self.plan(monkeypatch, {**TWELVE_HOUR_TIMEOUT, 'matlab': whole_day}, 'hours')
        assert planned.caps['matlab'] == 86400
        assert planned.size == 8
        assert sweep.band_of(planned.budget['matlab']) == 86400

    def test_plan_prints_a_cap_per_side(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
        rows = STATES_VS_TAUC
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
        lists = {name: (['a/b.py'] if name == 'seconds' else []) for name in sweep.TIERS}
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        sweep.command_plan(
            argparse.Namespace(
                only='seconds',
                examples=None,
                verbose=True,
                include_infeasible=False,
                sizes=None,
                device='cpu',
                gpu_partition=None,
                sides=None,
            )
        )
        printed = capsys.readouterr().out
        assert "{'python': 3600, 'matlab': 10800}" in printed
        assert 'matlab 180 min: 1' in printed

    def test_each_side_is_retried_and_settled_against_its_own_cap(self, tmp_path: Path):
        plan = {
            'example': 'a/b.py',
            'tier': 'seconds',
            'size': 1,
            'budget_python': SECONDS_CAP,
            'budget_matlab': SECONDS_CAP,
            'cap_python': SECONDS_CAP,
            'cap_matlab': MINUTES_CAP,
        }
        sweep.append_tsv(tmp_path / 'plan.tsv', tuple(plan), [row(**plan)])
        sweep.append_tsv(
            tmp_path / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'TIMEOUT', 1, SECONDS_CAP), attempt('matlab', 'TIMEOUT', 1, SECONDS_CAP, task='2_0')],
        )
        state = sweep.assess(tmp_path)
        # Python ran its whole cap and is settled; MATLAB ran a third of its own
        assert state['ready'] == []
        assert [(task['side'], task['timeout_s']) for task in state['owed']] == [('matlab', MINUTES_CAP)]

    def test_the_reservation_counts_each_sides_retry_at_its_own_cap(self):
        # A seconds example of 2 cores: Python budgeted below its 1-hour cap,
        # MATLAB below its 3-hour cap. Each job asks for its band plus 10 minutes
        plan = [
            sweep.PlanRow('a/b.py', 'seconds', 2, {'python': 900, 'matlab': 3600}, {'python': 3600, 'matlab': 10800})
        ]
        first, retry = sweep.reservation(plan)
        assert first == pytest.approx(2 * (900 + 600) / 3600 + 2 * (3600 + 600) / 3600)
        assert retry == pytest.approx(2 * (3600 + 600) / 3600 + 2 * (10800 + 600) / 3600)


class TestTheArraysAsSubmitted:
    """What sbatch is asked for: the top rung's memory, a band and a time for
    every cap the rule can give, and the nodes kept off."""

    def submitted(
        self, rundir: Path, monkeypatch: pytest.MonkeyPatch, owed: list[dict[str, object]]
    ) -> list[list[str]]:
        """The submit.sh command lines submit_owed runs for these tasks, with an
        empty queue."""
        commands: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=f'{4100000 + len(commands)}\n', stderr='')

        monkeypatch.setattr(sweep, 'run', fake_run)
        monkeypatch.setattr(sweep, 'all_my_jobs', lambda: 0)
        sweep.submit_owed(rundir, owed, {})
        return commands

    @staticmethod
    def task(example: str, cores: int, timeout_s: int) -> dict[str, object]:
        """One owed task of a MATLAB side."""
        return {
            'side': 'matlab',
            'example': example,
            'stage': '5-matlab-hours',
            'timeout_s': timeout_s,
            'cores': cores,
            'attempt': 1,
            'rank': (2, example, 'matlab'),
        }

    @staticmethod
    def option(command: list[str], name: str) -> str | None:
        """The value of one --name=value option of a command line, or None."""
        values = [word.split('=', 1)[1] for word in command if word.startswith(f'--{name}=')]
        assert len(values) <= 1, command
        return values[0] if values else None

    def test_the_top_rung_asks_for_what_a_node_holds(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        commands = self.submitted(tmp_path, monkeypatch, [self.task('a/top.py', 48, 900)])
        [command] = commands
        per_core = self.option(command, 'mem-per-cpu')
        assert per_core == '5077M'
        assert 48 * int(per_core.rstrip('M')) <= NODE_HOLDS_MIB
        # sbatch refuses a --mem beside oneoff.sbatch's own --mem-per-cpu
        assert self.option(command, 'mem') is None

    def test_every_other_rung_asks_for_5300_mib_a_core(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rungs = (1, 2, 4, 8, 16, 32)
        commands = self.submitted(tmp_path, monkeypatch, [self.task(f'a/{n}.py', n, 900) for n in rungs])
        asked = {
            int(self.option(command, 'cpus-per-task') or 0): self.option(command, 'mem-per-cpu') for command in commands
        }
        assert asked == {cores: '5300M' for cores in rungs}

    def test_every_array_keeps_off_cn182(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        owed = [self.task('a/one.py', 1, 900), self.task('a/top.py', 48, 3600), self.task('a/long.py', 2, 86400)]
        commands = self.submitted(tmp_path, monkeypatch, owed)
        assert len(commands) == 3
        for command in commands:
            assert 'cn182' in (self.option(command, 'exclude') or '').split(','), command

    def test_a_cap_above_twelve_hours_gets_a_band_and_a_time_of_its_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Asked for 12 h 10 min, a 24-hour cap would be killed by SLURM before
        # the job could record its TIMEOUT
        [command] = self.submitted(tmp_path, monkeypatch, [self.task('a/long.py', 2, 86400)])
        assert seconds_of(self.option(command, 'time') or '0:0:0') == 86400 + 600

    def test_no_job_asks_for_more_time_than_lu48_gives(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # A longer request is accepted and then pends for good
        caps = (3600, 10800, 43200, 86400)
        commands = self.submitted(tmp_path, monkeypatch, [self.task(f'a/{cap}.py', 1, cap) for cap in caps])
        times = sorted(seconds_of(self.option(command, 'time') or '0:0:0') for command in commands)
        assert times == [cap + 600 for cap in caps]
        assert max(times) <= LU48_MAX_TIME_S


def write_plan(rundir: Path) -> None:
    """A plan of one seconds example, a/b.py, both sides at one core."""
    sweep.append_tsv(
        rundir / 'plan.tsv',
        ('example', 'tier', 'size', 'budget_python', 'budget_matlab', 'cap_python', 'cap_matlab'),
        [
            row(
                example='a/b.py',
                tier='seconds',
                size=1,
                budget_python=900,
                budget_matlab=900,
                cap_python=3600,
                cap_matlab=3600,
            )
        ],
    )


class TestThePriorityOrder:
    """The relay submits by the class the start was given, and by tier within it."""

    def write(self, rundir: Path, rows: list[dict[str, str]]) -> None:
        """A plan of these rows, each with one-core sides."""
        sweep.append_tsv(
            rundir / 'plan.tsv',
            ('example', 'tier', 'size', 'budget_python', 'budget_matlab', 'cap_python', 'cap_matlab', 'priority'),
            [
                {
                    'size': '1',
                    'budget_python': '900',
                    'budget_matlab': '900',
                    'cap_python': '3600',
                    'cap_matlab': '3600',
                    **entry,
                }
                for entry in rows
            ],
        )

    def test_a_lower_class_goes_first_whatever_its_tier(self, tmp_path: Path):
        self.write(
            tmp_path,
            [
                {'example': 'seconds/graded.py', 'tier': 'seconds', 'priority': '2'},
                {'example': 'hours/broken.py', 'tier': 'hours', 'priority': '1'},
                {'example': 'hours/never.py', 'tier': 'hours', 'priority': '0'},
                {'example': 'seconds/never.py', 'tier': 'seconds', 'priority': '0'},
            ],
        )
        order = [task['example'] for task in sweep.assess(tmp_path)['owed']]
        assert order[::2] == ['seconds/never.py', 'hours/never.py', 'hours/broken.py', 'seconds/graded.py']

    def test_a_plan_with_no_class_keeps_the_tier_order(self, tmp_path: Path):
        # A sweep that was started without --priority, or before it existed
        self.write(
            tmp_path,
            [
                {'example': 'hours/a.py', 'tier': 'hours', 'priority': ''},
                {'example': 'seconds/b.py', 'tier': 'seconds', 'priority': ''},
            ],
        )
        order = [task['example'] for task in sweep.assess(tmp_path)['owed']]
        assert order[::2] == ['seconds/b.py', 'hours/a.py']

    def test_the_file_is_read_and_a_missing_one_refuses(self, tmp_path: Path):
        path = tmp_path / 'priority.tsv'
        path.write_text('example\tclass\na/b.py\t0\nc/d.py\t2\n')
        assert sweep.read_priorities(path) == {'a/b.py': 0, 'c/d.py': 2}
        assert sweep.read_priorities(None) == {}
        with pytest.raises(SystemExit, match='missing or holds no row'):
            sweep.read_priorities(tmp_path / 'absent.tsv')


class TestARuntimeTableThatCannotBeRebuilt:
    """A builder's failure halts the sweep: its table would lag its ledger. The
    stage is rebuilt on the first run after the resume, rows or none."""

    def relay(
        self, rundir: Path, monkeypatch: pytest.MonkeyPatch, builds: list[int]
    ) -> tuple[list[str], list[list[str]], list[int]]:
        """One relay run over rundir with the queue empty and tables on, each
        builder exiting with the next of `builds`; the reasons it halted for,
        the builds it ran and the submissions it made."""
        (rundir / 'template.complete').write_text('-\n')
        conf = {'TEMPLATE': str(rundir / 'template'), 'TABLES': '1', 'COMMIT': '-', 'MIRROR_HEAD': '-'}
        halts: list[str] = []
        ran: list[list[str]] = []
        submitted: list[int] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            assert command[1].endswith('_runtimes.py'), command
            ran.append(command)
            return subprocess.CompletedProcess(command, builds.pop(0), stdout='', stderr='refused')

        def fake_submit(
            rundir: Path, owed: list[dict[str, object]], live: dict[str, int], conf: dict[str, str] | None = None
        ) -> int:
            submitted.append(len(owed))
            return 0

        monkeypatch.setattr(sweep, 'tree_is_safe', lambda rundir, conf: None)
        monkeypatch.setattr(sweep, 'live_tasks', lambda *names: {})
        monkeypatch.setattr(sweep, 'halt', lambda rundir, reason: halts.append(reason))
        monkeypatch.setattr(sweep, 'submit_owed', fake_submit)
        monkeypatch.setattr(sweep, 'run', fake_run)
        sweep.relay_once(rundir, conf)
        return halts, ran, submitted

    def test_a_failed_rebuild_halts_and_submits_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        write_plan(tmp_path)
        sweep.append_tsv(
            tmp_path / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'PASS', 1), attempt('matlab', 'PASS', 1, task='2_0')],
        )
        halts, ran, submitted = self.relay(tmp_path, monkeypatch, [0, 1])
        assert len(ran) == 2
        assert len(halts) == 1 and 'matlab_runtimes.py' in halts[0]
        assert submitted == []

    def test_the_stage_is_rebuilt_after_the_resume(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        write_plan(tmp_path)
        sweep.append_tsv(
            tmp_path / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'PASS', 1), attempt('matlab', 'PASS', 1, task='2_0')],
        )
        self.relay(tmp_path, monkeypatch, [0, 1])
        # No new rows: the failed stage alone is built again, and passes
        halts, ran, submitted = self.relay(tmp_path, monkeypatch, [0])
        assert [command[1] for command in ran] == ['scripts/matlab_runtimes.py']
        assert halts == []
        assert submitted == [0]
        # and then never again
        halts, ran, _ = self.relay(tmp_path, monkeypatch, [])
        assert ran == [] and halts == []


class TestJobLimitEvents:
    """run_capped.py tells a job's own memory ceiling from node-wide reclaim."""

    def test_the_events_are_read_from_the_job_cgroup(self, tmp_path: Path):
        job = tmp_path / 'slurmstepd.scope' / 'job_42'
        task = job / 'step_0' / 'user' / 'task_0'
        task.mkdir(parents=True)
        (task / 'cgroup.procs').write_text('1\n')
        (job / 'memory.events').write_text('low 0\nhigh 2\nmax 3\noom 1\noom_kill 1\noom_group_kill 0\n')
        assert run_capped.job_limit_events(str(task / 'cgroup.procs')) == 6

    def test_no_job_cgroup_reads_none(self, tmp_path: Path):
        task = tmp_path / 'user.slice' / 'session'
        task.mkdir(parents=True)
        (task / 'cgroup.procs').write_text('1\n')
        assert run_capped.job_limit_events(str(task / 'cgroup.procs')) is None


def fragment(rundir: Path, task: str, status: str = 'PASS', **facts: str) -> Path:
    """A fragment of example a/b.py's Python side, as oneoff.sbatch writes it."""
    path = rundir / 'frag' / 'python' / f'a_b.py.a1.{task}.row'
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'{status}|a/b.py|0|1.0|900|1.0|-|1|cgroup|oneoff|-|1|cpu', f'task={task}', 'side=python']
    lines += ['example=a/b.py', 'stage=1-python-seconds', 'attempt=1', 'cores=1', 'timeout_s=900']
    lines += [f'{key}={value}' for key, value in facts.items()]
    path.write_text('\n'.join(lines) + '\n')
    return path


class TestMerge:
    """A fragment is merged once, and only the fragments read are removed."""

    def fragment(self, rundir: Path, task: str, status: str = 'PASS', **facts: str) -> Path:
        return fragment(rundir, task, status, **facts)

    def test_a_fragment_already_recorded_is_not_recorded_again(self, tmp_path: Path):
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('python', 'PASS', 1, task='7_0')])
        path = self.fragment(tmp_path, '7_0')
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert [row['task'] for row in sweep.read_tsv(tmp_path / 'attempts.tsv')] == ['7_0']
        assert not path.exists()

    def test_a_fragment_that_arrives_after_the_read_is_kept(self, tmp_path: Path):
        fragments = sweep.collect_fragments(tmp_path)
        late = self.fragment(tmp_path, '8_0')
        sweep.record(tmp_path, fragments, [])
        assert late.exists()

    def test_a_run_on_a_dirty_tree_is_retried(self, tmp_path: Path):
        self.fragment(tmp_path, '9_0', src_dirty='3')
        [(_, recorded)] = sweep.collect_fragments(tmp_path)
        assert recorded['status'] == 'HARNESS'

    def test_the_start_and_its_checkout_are_kept(self, tmp_path: Path):
        # record() deletes the fragment, so attempts.tsv is the only record left
        facts = {
            'started': '2026-10-29T15:01:02+01:00',
            'ended': '2026-10-29T15:11:12+01:00',
            'commit_start': 'f402dc0e',
            'src_dirty_start': '0',
            'src_check': '1',
            'commit': 'f402dc0e',
            'src_dirty': '0',
        }
        path = self.fragment(tmp_path, '10_0', **facts)
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert not path.exists()
        [recorded] = sweep.read_tsv(tmp_path / 'attempts.tsv')
        assert {key: recorded.get(key) for key in facts if key != 'ended'} == {
            key: value for key, value in facts.items() if key != 'ended'
        }
        assert recorded['resolved'] == facts['ended']

    def test_cancelled_tasks_are_not_strikes(self):
        cancelled = [attempt('matlab', 'CANCELLED', 1, task=f'{n}_0') for n in range(3)]
        assert sweep.side_state(cancelled, 1, SECONDS_CAP)[0] == 'owed'

    def test_a_side_is_given_up_after_four_attempts_whatever_they_said(self):
        odd = [attempt('matlab', 'WEIRD', 1, task=f'{n}_0') for n in range(4)]
        assert sweep.side_state(odd[:3], 1, SECONDS_CAP)[0] == 'owed'
        assert sweep.side_state(odd, 1, SECONDS_CAP)[0] == 'gaveup'

    def test_the_breaker_counts_failures_of_every_kind(self):
        many_fail = [attempt('python', 'FAIL', 1, task=f'{n}_0') for n in range(10)]
        assert sweep.breaker_trips(many_fail)
        assert not sweep.breaker_trips(many_fail[:9])
        passes = [attempt('python', 'PASS', 1, task=f'{n}_1') for n in range(11)]
        assert not sweep.breaker_trips(many_fail + passes)


def fake_sacct(never_started: dict[str, str], started: dict[str, str]):
    """sacct as it answers: a task cancelled
    before it started has no record of its own, and only its array's id,
    queried with --array, lists it; a task that started is listed by either."""

    def fake(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        asked = set(command[command.index('-j') + 1].split(','))
        lines = [f'{task}|{state}' for task, state in started.items() if {task, task.split('_')[0]} & asked]
        if '--array' in command:
            lines += [f'{task}|{state}' for task, state in never_started.items() if task.split('_')[0] in asked]
        return subprocess.CompletedProcess(command, 0, stdout=''.join(f'{line}\n' for line in lines), stderr='')

    return fake


class TestRecovery:
    """What a cancel, a halt and a resume leave behind, and one sweep at a time."""

    def tasks(self, rundir: Path, *ids: str) -> None:
        submitted = dict(side='python', example='a/b.py', stage='1-python-seconds', attempt=1, cores=1, timeout_s=900)
        sweep.append_tsv(rundir / 'tasks.tsv', sweep.TASK_FIELDS, [row(task=task, **submitted) for task in ids])

    def relay(
        self,
        rundir: Path,
        monkeypatch: pytest.MonkeyPatch,
        why: str | None = None,
        sacct: object = None,
        staged: bool = True,
    ) -> list[str]:
        """One relay run over rundir with the queue empty; the reasons it
        halted for. Unstaged, any command it runs fails the test."""
        if staged:
            (rundir / 'template.complete').write_text('-\n')
        conf = {'TEMPLATE': str(rundir / 'template'), 'TABLES': '0', 'COMMIT': '-', 'MIRROR_HEAD': '-'}
        halts: list[str] = []
        monkeypatch.setattr(sweep, 'tree_is_safe', lambda rundir, conf: why)
        monkeypatch.setattr(sweep, 'live_tasks', lambda *names: {})
        monkeypatch.setattr(sweep, 'halt', lambda rundir, reason: halts.append(reason))
        monkeypatch.setattr(sweep, 'submit_owed', lambda rundir, owed, live, conf=None: 0)
        monkeypatch.setattr(sweep, 'run', sacct or (lambda command, **kwargs: pytest.fail(f'ran {command}')))
        sweep.relay_once(rundir, conf)
        return halts

    def start(
        self,
        rundir: Path,
        monkeypatch: pytest.MonkeyPatch,
        queue: dict[str, list[str]] | None = None,
        running: dict[str, int] | None = None,
        device: str = 'cpu',
        options: dict[str, object] | None = None,
    ) -> list[Path]:
        """`start` on rundir, for this device, with these jobs of the user in
        the queue, by job name; the RUNDIRs whose relay it queued."""
        relays: list[Path] = []
        jobs = queue or {}
        monkeypatch.setattr(
            sweep, 'queued', lambda names: [job for name in names.split(',') for job in jobs.get(name, [])]
        )
        monkeypatch.setattr(sweep, 'live_tasks', lambda *names: running or {})
        monkeypatch.setattr(sweep, 'queue_relay', lambda rundir, begin: relays.append(rundir))
        # A start that goes on to select the corpus has passed every refusal
        monkeypatch.setattr(
            sweep,
            'derive_lists',
            lambda only, examples, include_infeasible=False: pytest.fail('start went past its refusals'),
        )
        settings = {
            'rundir': rundir,
            'output_root': rundir.parent / 'output',
            'only': 'seconds',
            'examples': None,
            'no_tables': True,
            'keep_captures': False,
            'priority': None,
            **NEW_START_DEFAULTS,
            'device': device,
            **(options or {}),
        }
        args = argparse.Namespace(**settings)
        sweep.command_start(args)
        return relays

    def statuses(self, rundir: Path) -> dict[str, tuple[str, str]]:
        """attempts.tsv as {task: (status, row)}."""
        return {
            attempt['task']: (attempt['status'], attempt['row']) for attempt in sweep.read_tsv(rundir / 'attempts.tsv')
        }

    def test_a_task_cancelled_before_it_started_is_cancelled(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tasks(tmp_path, '5_0', '5_1')
        monkeypatch.setattr(sweep, 'run', fake_sacct({'5_0': 'CANCELLED by 1', '5_1': 'CANCELLED by 1'}, {}))
        assert [attempt['status'] for attempt in sweep.find_lost(tmp_path, {}, [])] == ['CANCELLED', 'CANCELLED']

    def test_a_task_with_no_fragment_is_lost_unless_judged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tasks(tmp_path, '6_0')
        monkeypatch.setattr(sweep, 'run', fake_sacct({}, {'6_0': 'COMPLETED'}))
        assert sweep.find_lost(tmp_path, {}, [])[0]['status'] == 'LOST'
        assert sweep.find_lost(tmp_path, {}, [], frozenset({'6_0'}))[0]['status'] == 'CANCELLED'

    def test_a_judged_task_needs_no_answer_from_sacct(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tasks(tmp_path, '6_1')
        monkeypatch.setattr(sweep, 'run', lambda command, **kwargs: pytest.fail('sacct was asked'))
        assert sweep.find_lost(tmp_path, {}, [], frozenset({'6_1'}))[0]['status'] == 'CANCELLED'

    def test_a_failed_sacct_is_not_read_as_lost(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tasks(tmp_path, '7_0')
        failed = subprocess.CompletedProcess(['sacct'], 1, stdout='', stderr='slurmdbd down')
        monkeypatch.setattr(sweep, 'run', lambda command, **kwargs: failed)
        with pytest.raises(RuntimeError):
            sweep.find_lost(tmp_path, {}, [])

    def test_the_checkout_is_checked_before_anything_is_staged_or_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        path = fragment(tmp_path, '8_0')
        assert self.relay(tmp_path, monkeypatch, why='src/ differs', staged=False) == ['src/ differs']
        assert path.exists()
        assert not (tmp_path / 'attempts.tsv').exists()

    def test_a_resumed_run_records_what_a_person_judged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        paths = [fragment(tmp_path, f'{n}_0', 'FAIL') for n in range(10)]
        assert len(self.relay(tmp_path, monkeypatch)) == 1
        assert all(path.exists() for path in paths)
        # The same fragments, after a person judged them and resumed
        (tmp_path / 'resumed.txt').write_text(''.join(f'{n}_0\n' for n in range(10)))
        assert self.relay(tmp_path, monkeypatch) == []
        assert len(self.statuses(tmp_path)) == 10
        assert not (tmp_path / 'resumed.txt').exists()

    def test_the_breaker_still_weighs_what_was_not_judged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        paths = [fragment(tmp_path, f'{n}_0', 'FAIL') for n in range(10)]
        (tmp_path / 'resumed.txt').write_text('99_0\n')
        assert len(self.relay(tmp_path, monkeypatch)) == 1
        assert all(path.exists() for path in paths)

    def test_a_judged_task_with_no_fragment_is_discarded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tasks(tmp_path, '2_0', '2_1')
        (tmp_path / 'resumed.txt').write_text('2_0\n')
        sacct = fake_sacct({}, {'2_0': 'COMPLETED', '2_1': 'COMPLETED'})
        assert self.relay(tmp_path, monkeypatch, sacct=sacct) == []
        assert self.statuses(tmp_path) == {
            '2_0': ('CANCELLED', 'discarded on resume after a halt'),
            '2_1': ('LOST', 'sacct COMPLETED'),
        }

    def test_the_marker_survives_a_run_that_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / 'resumed.txt').write_text('3_0\n')

        def squeue_down(*names: str) -> dict[str, int]:
            raise RuntimeError('squeue failed')

        (tmp_path / 'template.complete').write_text('-\n')
        monkeypatch.setattr(sweep, 'tree_is_safe', lambda rundir, conf: None)
        monkeypatch.setattr(sweep, 'live_tasks', squeue_down)
        conf = {'TEMPLATE': str(tmp_path / 'template'), 'TABLES': '0', 'COMMIT': '-', 'MIRROR_HEAD': '-'}
        with pytest.raises(RuntimeError):
            sweep.relay_once(tmp_path, conf)
        assert (tmp_path / 'resumed.txt').read_text() == '3_0\n'

    def test_a_second_sweep_cannot_start_beside_a_live_one(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        with pytest.raises(SystemExit, match='a cpu sweep of this user is in the queue'):
            self.start(tmp_path / 'second', monkeypatch, queue={'spintropy-oneoff': ['3905300_0']})
        assert not (tmp_path / 'second').exists()

    def test_a_legacy_sweep_blocks_a_new_one(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        with pytest.raises(SystemExit, match='a cpu sweep of this user is in the queue'):
            self.start(tmp_path / 'second', monkeypatch, queue={'spintropy-weekend': ['3905301']})

    @pytest.mark.parametrize(
        ('device', 'queue'),
        [
            ('gpu', {'spintropy-oneoff': ['3905310_0'], 'spintropy-relay': ['3905311']}),
            ('gpu', {'spintropy-weekend': ['3905312']}),
            ('cpu', {'spintropy-oneoff-gpu': ['3905313_0'], 'spintropy-relay-gpu': ['3905314']}),
            ('cpu', {'spintropy-weekend-gpu': ['3905315']}),
        ],
        ids=['gpu-beside-cpu', 'gpu-beside-legacy-cpu', 'cpu-beside-gpu', 'cpu-beside-legacy-gpu'],
    )
    def test_a_sweep_of_the_other_device_does_not_block_a_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, queue: dict[str, list[str]]
    ):
        # Whatever stops this start, it is not the other device's sweep in the queue
        with pytest.raises(BaseException) as stopped:
            self.start(tmp_path / 'second', monkeypatch, queue=queue, device=device)
        assert 'is in the queue' not in str(stopped.value)

    @pytest.mark.parametrize(
        'queue',
        [
            {'spintropy-oneoff-gpu': ['3905316_0']},
            {'spintropy-relay-gpu': ['3905317']},
            {'spintropy-weekend-gpu': ['3905318']},
        ],
        ids=['its-tasks', 'its-relay', 'legacy-gpu-sweep'],
    )
    def test_a_second_gpu_sweep_cannot_start_beside_a_live_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queue: dict[str, list[str]]
    ):
        with pytest.raises(SystemExit, match='a gpu sweep of this user is in the queue'):
            self.start(tmp_path / 'second', monkeypatch, queue=queue, device='gpu')
        assert not (tmp_path / 'second').exists()

    def test_a_side_run_has_job_names_of_its_own(self):
        assert sweep.job_names({'TAG': 'rerun'}) == ('spintropy-relay-rerun', 'spintropy-oneoff-rerun')
        assert sweep.job_names({'DEVICE': 'gpu', 'TAG': 'rerun'}) == (
            'spintropy-relay-gpu-rerun',
            'spintropy-oneoff-gpu-rerun',
        )
        assert sweep.sweep_names('cpu', 'rerun') == 'spintropy-relay-rerun,spintropy-oneoff-rerun'
        assert '--job-name=spintropy-oneoff-rerun' in sweep.array_options(1, 900, 3, tag='rerun')
        assert '--job-name=spintropy-oneoff' in sweep.array_options(1, 900, 3)

    @pytest.mark.parametrize(
        ('options', 'message'),
        [
            ({'tag': 'Re-run'}, 'lower-case letters and digits'),
            ({'tag': 'gpu'}, 'lower-case letters and digits'),
            ({'tag': 'rerun', 'no_tables': False}, 'needs --no-tables'),
            ({'tag': 'rerun', 'output_root': None}, 'needs an --output-root'),
            ({'tag': 'rerun', 'output_root': sweep.PROJDIR / 'Validation'}, 'needs an --output-root'),
        ],
        ids=['bad-name', 'gpu-suffix', 'tables', 'no-root', 'default-root'],
    )
    def test_a_side_run_that_could_disturb_a_sweep_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, object], message: str
    ):
        with pytest.raises(SystemExit, match=message):
            self.start(tmp_path / 'side', monkeypatch, options=options)
        assert not (tmp_path / 'side').exists()

    def test_a_side_run_starts_beside_a_sweep_and_not_beside_itself(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # The other sweep's jobs in the queue do not stop it; whatever does, it is not them
        queue = {'spintropy-oneoff': ['3905320_0'], 'spintropy-relay': ['3905321']}
        with pytest.raises(BaseException) as stopped:
            self.start(tmp_path / 'side', monkeypatch, queue=queue, options={'tag': 'rerun'})
        assert 'is in the queue' not in str(stopped.value)
        with pytest.raises(SystemExit, match='is in the queue'):
            self.start(
                tmp_path / 'again', monkeypatch, queue={'spintropy-relay-rerun': ['3905322']}, options={'tag': 'rerun'}
            )

    def test_each_device_has_job_names_of_its_own(self):
        assert sweep.job_names({}) == ('spintropy-relay', 'spintropy-oneoff')
        assert sweep.job_names({'DEVICE': 'cpu'}) == ('spintropy-relay', 'spintropy-oneoff')
        assert sweep.job_names({'DEVICE': 'gpu'}) == ('spintropy-relay-gpu', 'spintropy-oneoff-gpu')
        assert not set(sweep.sweep_names('cpu').split(',')) & set(sweep.sweep_names('gpu').split(','))

    def test_a_gpu_sweeps_relay_reads_and_cancels_its_own_jobs_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # halt, queue_relay, status and stop name the GPU sweep's jobs, never the CPU sweep's
        (tmp_path / 'oneoff.conf').write_text("DEVICE='gpu'\nGPU_PARTITION='gpux'\n")
        commands: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(
                command, 0, stdout='' if 'squeue' in command else 'Submitted batch job 1\n', stderr=''
            )

        monkeypatch.setattr(sweep, 'run', fake_run)
        sweep.halt(tmp_path, 'a test')
        sweep.queue_relay(tmp_path, None)
        sweep.command_status(argparse.Namespace(rundir=tmp_path))
        sweep.command_stop(argparse.Namespace(rundir=tmp_path, arrays=True))
        named = [word for command in commands for word in command if 'spintropy-' in word]
        assert len(named) >= 6, commands
        assert all(word.endswith('-gpu') for word in named), named

    def test_a_halted_sweep_does_not_restart(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        (tmp_path / 'HALTED.txt').write_text('halted\n')
        with pytest.raises(SystemExit, match='HALTED.txt exists'):
            self.start(tmp_path, monkeypatch)

    def test_a_resume_refuses_while_a_relay_is_queued(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        with pytest.raises(SystemExit, match='is in the queue'):
            self.start(tmp_path, monkeypatch, queue={'spintropy-relay': ['3905302']})

    @pytest.mark.parametrize(
        'queue',
        [
            {'spintropy-weekend': ['3905303']},
            {'spintropy-oneoff': ['3905305_4']},
        ],
        ids=['legacy-sweep', 'another-sweeps-task'],
    )
    def test_a_resume_refuses_beside_another_sweep(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queue: dict[str, list[str]]
    ):
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        self.tasks(tmp_path, '1_0')
        with pytest.raises(SystemExit, match='a cpu sweep of this user is in the queue'):
            self.start(tmp_path, monkeypatch, queue=queue)

    def test_a_resume_after_a_halt_runs_beside_its_own_tasks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # The halt cancelled its pending tasks; one of its own is still running
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        (tmp_path / 'halted_at.txt').write_text('-\n')
        self.tasks(tmp_path, '4100001_0', '4100001_1', '4100001_2')
        queue = {'spintropy-oneoff': ['4100001_0']}
        assert self.start(tmp_path, monkeypatch, queue=queue, running={'4100001_0': 1}) == [tmp_path.resolve()]
        assert (tmp_path / 'resumed.txt').read_text() == '4100001_1\n4100001_2\n'

    def test_resuming_after_a_halt_notes_the_judged_tasks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        (tmp_path / 'halted_at.txt').write_text('-\n')
        # 1_0 is recorded, 1_1 finished and was judged, 1_2 is still running
        self.tasks(tmp_path, '1_0', '1_1', '1_2')
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('python', 'PASS', 1, task='1_0')])
        assert self.start(tmp_path, monkeypatch, running={'1_2': 1}) == [tmp_path.resolve()]
        assert (tmp_path / 'resumed.txt').read_text() == '1_1\n'
        assert not (tmp_path / 'halted_at.txt').exists()

    def test_a_plain_resume_exempts_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / 'oneoff.conf').write_text("COMMIT='-'\n")
        self.tasks(tmp_path, '1_1')
        assert self.start(tmp_path, monkeypatch) == [tmp_path.resolve()]
        assert not (tmp_path / 'resumed.txt').exists()

    def test_a_halt_leaves_the_marker_a_resume_needs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        done = subprocess.CompletedProcess(['scancel'], 0, stdout='', stderr='')
        monkeypatch.setattr(sweep, 'run', lambda command, **kwargs: done)
        sweep.halt(tmp_path, 'a test')
        assert (tmp_path / 'HALTED.txt').exists()
        assert (tmp_path / 'halted_at.txt').exists()


def runtime_table(tiers: dict[str, str]) -> str:
    """A runtime table in which each example has this measured tier: the
    columns guards_select_tier reads, and those the plan sizes both sides from."""
    header = 'example\tdeclared_tier\tstatus\tmeasured_s\tcpu_s\tmeasured_tier\tpeak_rss_mb\tmeasured_on\n'
    rows = ''.join(f'{example}\t-\tPASS\t10.0\t10.0\t{tier}\t100.0\t2026-10-18\n' for example, tier in tiers.items())
    return header + rows


def sweep_in_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str) -> types.ModuleType:
    """SWEEP_UNDER_TEST, loaded from a tree of its own beside the repository's
    runner_guards.sh and what it sources, and the sizing module and what it
    imports, with this runtime table and a hold-out list that holds nothing
    out. The copy's PROJDIR is the tree, so the tables, the hold-out list and
    the scratch file it uses are the tree's."""
    tree = tmp_path / 'tree'
    (tree / 'scripts' / 'lib').mkdir(parents=True)
    (tree / 'tmp').mkdir()
    (tree / 'Validation' / 'corpus').mkdir(parents=True)
    shutil.copy2(SWEEP_UNDER_TEST, tree / 'scripts' / 'oneoff_sweep.py')
    for library in sorted((ROOT / 'scripts' / 'lib').glob('*.sh')) + sorted((ROOT / 'scripts' / 'lib').glob('*.py')):
        shutil.copy2(library, tree / 'scripts' / 'lib' / library.name)
    (tree / 'Validation' / 'spintropy_runtimes.tsv').write_text(table)
    (tree / 'Validation' / 'corpus' / 'infeasible.txt').write_text('example\twhy\n')
    # The tree has no host profile and no host.conf, and selecting a tier needs neither
    monkeypatch.setenv('HOST_PROFILE', 'none')
    monkeypatch.setenv('GUARDS_HOST_CONF', str(tmp_path / 'no-host.conf'))
    # Registered before it runs, because dataclasses looks PlanRow's module up in sys.modules
    spec = importlib.util.spec_from_file_location('oneoff_sweep_in_tree', tree / 'scripts' / 'oneoff_sweep.py')
    assert spec is not None and spec.loader is not None
    sweep_copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, sweep_copy)
    spec.loader.exec_module(sweep_copy)
    return sweep_copy


class TestTierLists:
    """Each example is listed in its own tier alone, and a tier that matches
    nothing is empty. guards_select_tier writes its file only when an example
    matches, so one file shared by every tier would still hold the previous
    tier's list when a tier matched nothing, and a plan frozen from those lists
    would cap each example of that list at the unknown tier's 3 h."""

    @pytest.mark.parametrize(
        'tiers',
        [
            {'a/fast.py': 'seconds', 'a/slow.py': 'minutes', 'b/long.py': 'hours', 'b/longer.py': 'hours'},
            {'a/fast.py': 'seconds', 'b/long.py': 'hours'},
            {'a/slow.py': 'minutes', 'b/long.py': 'hours'},
        ],
        ids=['no-example-untiered', 'no-minutes-example', 'no-seconds-example'],
    )
    def test_every_example_is_listed_once_in_its_own_tier(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiers: dict[str, str]
    ):
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, runtime_table(tiers))
        lists = sweep_copy.derive_lists(set(sweep_copy.TIERS), None)
        assert lists == {tier: [example for example in tiers if tiers[example] == tier] for tier in sweep_copy.TIERS}
        plan = sweep_copy.plan_rows(lists)
        assert sorted((plan_row.example, plan_row.tier) for plan_row in plan) == sorted(tiers.items())

    @pytest.mark.parametrize(
        ('table', 'reason'),
        [
            # Its stderr ends with the line an empty tier prints, after awk's own
            ('example\tstatus\nb/long.py\tPASS\n', 'no measured_tier/declared_tier column'),
            ('', 'which does not exist yet'),
        ],
        ids=['no-tier-columns', 'empty-table'],
    )
    def test_any_other_failure_still_stops_the_selection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str, reason: str
    ):
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, table)
        with pytest.raises(SystemExit, match=reason):
            sweep_copy.derive_lists(set(sweep_copy.TIERS), None)


class TestTierListsByHand:
    """The tiers of a table worked out by hand from the selection's rules (a
    measured tier stands; a lower bound moves one tier up; a declared tier
    stands in for a missing measurement; neither is unknown), with the middle
    tier empty and a later one not, and one example held out. Each example is
    planned once, in its own tier, each side's budget within its cap."""

    def test_an_empty_middle_tier_takes_nothing_from_the_tier_before_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # One example for each rule of the selection, and one held out
        header = 'example\tdeclared_tier\tstatus\tmeasured_s\tcpu_s\tmeasured_tier\tpeak_rss_mb\tmeasured_on\n'
        cells = [
            ('a/measured_seconds.py', '-', 'seconds'),
            ('a/bounded_seconds.py', 'seconds', '>=seconds'),
            ('a/declared_minutes.py', 'minutes', '-'),
            ('b/neither.py', '-', '-'),
            ('b/held_out.py', '-', 'seconds'),
        ]
        rows = ''.join(
            f'{example}\t{declared}\tPASS\t10.0\t10.0\t{measured}\t100.0\t2026-10-18\n'
            for example, declared, measured in cells
        )
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, header + rows)
        (tmp_path / 'tree' / 'Validation' / 'corpus' / 'infeasible.txt').write_text(
            'example\twhy\nb/held_out.py\tnever finishes\n'
        )

        # Each example in its own tier alone, the middle tier empty
        lists = sweep_copy.derive_lists(set(sweep_copy.TIERS), None)
        assert lists == {
            'seconds': ['a/measured_seconds.py'],
            'minutes': ['a/bounded_seconds.py', 'a/declared_minutes.py'],
            'hours': [],
            'unknown': ['b/neither.py'],
        }

        # Each example planned once, each side's budget within its cap
        plan = sweep_copy.plan_rows(lists)
        assert len({plan_row.example for plan_row in plan}) == len(plan) == 4
        for plan_row in plan:
            for side, budget in plan_row.budget.items():
                assert budget <= plan_row.caps[side], (plan_row.example, side)


class TestOneExampleFromTheTablesToTheQueue:
    """extremes/fluoroisooctane.py, whose two rows are the sweep's own, through
    `start`, the relay's `assess` and `submit_owed`, with nothing between them
    written by hand: a cap that `start` fails to record reaches no array.

    The values are worked by hand from those rows. MATLAB ran out of time at
    the 12-hour cap, so it gets the day and room for four times its
    bound: 4 x 126,936.938 / 86,400 = 5.88, 6 cores, rung 8. Python's FAIL in
    92.5 s sets nothing, and the example's tier, hours, sets its cap. A job asks
    for its band plus 600 s.
    """

    ROWS = {
        'python': row(status='FAIL', measured_s=92.5, cpu_s=92.5, peak_rss_mb=4476.8, cores=4),
        'matlab': row(status='TIMEOUT', measured_s=43200.6, cpu_s=126936.938, peak_rss_mb=8401.2, cores=4),
    }
    COMMAND_STDOUT = '4100001\n'

    def started(self, rundir: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        """Run `start` on these rows with the queue empty; the list that will
        hold every command line run from here on."""
        commands: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=self.COMMAND_STDOUT, stderr='')

        lists = {tier: (['a/b.py'] if tier == 'hours' else []) for tier in sweep.TIERS}
        monkeypatch.setattr(sweep, 'run', fake_run)
        monkeypatch.setattr(sweep, 'all_my_jobs', lambda: 0)
        monkeypatch.setattr(sweep, 'queued', lambda names: [])
        monkeypatch.setattr(sweep, 'queue_relay', lambda rundir, begin: None)
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(
            sweep, 'runtime_rows', lambda: ({'a/b.py': self.ROWS['python']}, {'a/b.py': self.ROWS['matlab']})
        )
        args = argparse.Namespace(
            rundir=rundir,
            output_root=rundir.parent / 'output',
            only='hours',
            examples=None,
            no_tables=True,
            keep_captures=False,
            priority=None,
            **NEW_START_DEFAULTS,
        )
        sweep.command_start(args)
        commands.clear()
        return commands

    @staticmethod
    def owed(rundir: Path) -> dict[str, tuple[int, int]]:
        """What the relay owes now: {side: (cores, seconds)}."""
        return {task['side']: (task['cores'], task['timeout_s']) for task in sweep.assess(rundir)['owed']}

    def test_the_first_wave_asks_sbatch_for_each_sides_own_time(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        commands = self.started(tmp_path, monkeypatch)
        assert self.owed(tmp_path) == {'python': (8, 43200), 'matlab': (8, 86400)}
        sweep.submit_owed(tmp_path, sweep.assess(tmp_path)['owed'], {})
        # Each listing is named <stamp>-<side>-c<cores>-<band>.txt
        by_side = {Path(command[-1]).name.split('-')[1]: command for command in commands}
        assert len(commands) == 2
        for side, time in (('python', '12:10:00'), ('matlab', '24:10:00')):
            assert f'--time={time}' in by_side[side]
            assert '--cpus-per-task=8' in by_side[side]
            assert '--mem-per-cpu=5300M' in by_side[side]
            assert '--exclude=cn182' in by_side[side]

    def test_a_move_up_gives_each_side_the_cap_start_recorded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.started(tmp_path, monkeypatch)
        # Python's run at 8 cores is killed for memory: both sides move to 16,
        # each at its own cap, and the MATLAB day is not read as its tier's 12 h
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('python', 'CAPPED', 8, 43200)])
        assert self.owed(tmp_path) == {'python': (16, 43200), 'matlab': (16, 86400)}
        # MATLAB's whole day at 16 cores is final, and so is Python's FAIL
        settled = [
            attempt('python', 'FAIL', 16, 43200, task='2_0'),
            attempt('matlab', 'TIMEOUT', 16, 86400, task='3_0'),
        ]
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, settled)
        state = sweep.assess(tmp_path)
        assert state['owed'] == []
        assert {item['side'] for item in state['ready']} == {'python', 'matlab'}

    def test_a_timeout_short_of_the_recorded_day_is_retried_at_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        self.started(tmp_path, monkeypatch)
        # 12 hours is the tier's cap, not this side's
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('matlab', 'TIMEOUT', 8, 43200)])
        assert self.owed(tmp_path)['matlab'] == (8, 86400)


class TestWhatTheJobWritesIsWhatTheRecordKeeps:
    """The keys are read from the job script itself, not typed from the sweep's
    list, so a rename on either side fails here."""

    KEPT = ('started', 'commit_start', 'src_dirty_start', 'src_check', 'commit', 'src_dirty', 'node', 'job')

    def test_every_key_named_is_written_by_the_job_and_kept_by_the_record(self, tmp_path: Path):
        job_script = (ROOT / 'scripts' / 'submit' / 'slurm' / 'oneoff.sbatch').read_text()
        written_by_job = set(re.findall(r'echo "(\w+)=', job_script))
        assert set(self.KEPT) <= written_by_job
        lines = ['PASS|a/b.py|0|1.0|900|1.0|-|1|cgroup|oneoff|-|1|cpu', 'task=7_0', 'side=python', 'example=a/b.py']
        lines += ['stage=1-python-seconds', 'attempt=1', 'cores=1', 'timeout_s=900', 'ended=2026-11-04T08:00:00+01:00']
        lines += [f'{key}=value-of-{key}' for key in self.KEPT if key != 'src_dirty'] + ['src_dirty=0']
        path = tmp_path / 'frag' / 'python' / 'a_b.py.a1.7_0.row'
        path.parent.mkdir(parents=True)
        path.write_text('\n'.join(lines) + '\n')
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        [recorded] = sweep.read_tsv(tmp_path / 'attempts.tsv')
        for key in self.KEPT:
            assert recorded[key] == ('0' if key == 'src_dirty' else f'value-of-{key}')


# ------------------------------------------------------------- the GPU arm ---

#: The script's queue_relay, which the tests that run `start` replace with a stand-in.
QUEUE_RELAY = sweep.queue_relay

#: The GPU partition of these tests' host profile, which is no real partition's name.
TEST_PARTITION = 'gpu-part-of-the-test'

#: What a job of a GPU sweep adds to its fragment (a Python side's).
GPU_FACTS = {
    'device': 'gpu',
    'gpu_name': 'NVIDIA A100-PCIE-40GB',
    'gpu_samples': '12',
    'gpu_util_max': '97',
    'gpu_peak_mib': '30123',
    'gpu_forced': '1',
    'gpu_backend': 'gpu',
    'gpu_line': 'gpu',
}


def start_in_a_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: object) -> Path:
    """`start` of a sweep of one hours example, a/b.py (the rows of
    TestOneExampleFromTheTablesToTheQueue: 8 cores, Python capped at 12 h and
    MATLAB at a day), with the queue empty, in a repository of its own, so that
    no default path is the checkout's. Returns the RUNDIR, resolved, as
    `start` records every path."""
    repository = tmp_path / 'repository'
    repository.mkdir(exist_ok=True)
    rows = TestOneExampleFromTheTablesToTheQueue.ROWS
    lists = {tier: (['a/b.py'] if tier == 'hours' else []) for tier in sweep.TIERS}
    # Every command succeeds, the queue is empty, and the plan holds the one example
    done = subprocess.CompletedProcess(['git'], 0, stdout='4100001\n', stderr='')
    monkeypatch.setattr(sweep, 'PROJDIR', repository)
    monkeypatch.setattr(sweep, 'run', lambda command, **kwargs: done)
    monkeypatch.setattr(sweep, 'queued', lambda names: [])
    monkeypatch.setattr(sweep, 'queue_relay', lambda rundir, begin: None)
    monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
    monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
    # Not every copy of the script under test (ONEOFF_SWEEP_UNDER_TEST) defines it, hence raising=False
    monkeypatch.setattr(sweep, 'gpu_partition', lambda: TEST_PARTITION, raising=False)
    settings = {
        'rundir': tmp_path / 'rundir',
        'output_root': None,
        'only': 'hours',
        'examples': None,
        'no_tables': False,
        'keep_captures': False,
        'priority': None,
        **NEW_START_DEFAULTS,
        **options,
    }
    sweep.command_start(argparse.Namespace(**settings))
    return (tmp_path / 'rundir').resolve()


def conf_lines(rundir: Path) -> dict[str, str]:
    """oneoff.conf's KEY=value lines, in the order written."""
    return sweep.read_conf(rundir)


def submitted_commands(
    rundir: Path,
    monkeypatch: pytest.MonkeyPatch,
    owed: list[dict[str, object]],
    live: dict[str, int] | None = None,
    device: str | None = None,
    **conf_more: str,
) -> list[list[str]]:
    """The submit.sh command lines submit_owed runs for these tasks: called
    with no conf, which it takes for a CPU sweep whose arrays name no account,
    or, with a device or any other conf line named, with a conf of those
    lines. A GPU sweep's conf records TEST_PARTITION unless another is named,
    and the host profile is never asked."""
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=f'{4100000 + len(commands)}\n', stderr='')

    monkeypatch.setattr(sweep, 'run', fake_run)
    monkeypatch.setattr(sweep, 'all_my_jobs', lambda: 0)
    if device is None and not conf_more:
        sweep.submit_owed(rundir, owed, live or {})
        return commands
    conf = dict(conf_more)
    if device == 'gpu':
        conf = {'DEVICE': 'gpu', 'GPU_PARTITION': TEST_PARTITION, **conf_more}
    monkeypatch.setattr(sweep, 'gpu_partition', lambda: pytest.fail('a submission read the host profile'))
    sweep.submit_owed(rundir, owed, live or {}, conf)
    return commands


def owed_task(example: str, cores: int, timeout_s: int, side: str = 'python', **more: object) -> dict[str, object]:
    """One owed task, as assess lists it, less the band unless one is given."""
    stage = '6-python-hours' if side == 'python' else '5-matlab-hours'
    return {
        'side': side,
        'example': example,
        'stage': stage,
        'timeout_s': timeout_s,
        'cores': cores,
        'attempt': 1,
        'rank': (0, 2, example, side),
        **more,
    }


class TestACpuSweepIsWhatItWas:
    """The CPU path beside the GPU arm: the same arrays, the same conf, the
    same output root, and captures moved aside only in Validation/."""

    def test_a_cpu_array_is_submitted_with_the_options_it_always_had(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        owed = [owed_task('a/one.py', 8, 43200), owed_task('a/two.py', 8, 43200)]
        [command] = submitted_commands(tmp_path, monkeypatch, owed)
        assert command[:-1] == [
            'bash',
            'scripts/submit/slurm/submit.sh',
            '--parsable',
            '--job-name=spintropy-oneoff',
            '--cpus-per-task=8',
            '--mem-per-cpu=5300M',
            '--time=12:10:00',
            '--array=0-1',
            '--exclude=cn182',
            'scripts/submit/slurm/oneoff.sbatch',
            str(tmp_path),
        ]
        assert not [word for word in command if word.startswith(('--partition', '--gres', '-p'))]

    def test_a_cpu_sweep_is_not_held_to_the_gpu_limit(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        owed = [owed_task(f'a/{n}.py', 1, 900) for n in range(10)]
        [command] = submitted_commands(tmp_path, monkeypatch, owed)
        assert '--array=0-9' in command

    def test_a_cpu_start_writes_the_conf_it_always_did(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        output = tmp_path / 'output'
        rundir = start_in_a_repository(tmp_path, monkeypatch, output_root=output)
        conf = conf_lines(rundir)
        assert list(conf) == ['CREATED', 'COMMIT', 'MIRROR_HEAD', 'OUTPUT_ROOT', 'TEMPLATE', 'TABLES']
        assert conf['OUTPUT_ROOT'] == str(output.resolve()) and conf['TABLES'] == '1'
        for name in ('gpu.tsv', 'sizes.tsv', 'force_gpu.txt'):
            assert not (rundir / name).exists(), name

    def test_a_cpu_sweep_moves_no_capture_aside_outside_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        output = tmp_path / 'output'
        (output / 'python-data').mkdir(parents=True)
        (output / 'python-data' / 'old.npz').write_text('old\n')
        start_in_a_repository(tmp_path, monkeypatch, output_root=output)
        assert sorted(path.name for path in output.iterdir()) == ['python-data']

    def test_a_cpu_sweeps_captures_in_validation_move_aside(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        validation = tmp_path / 'repository' / 'Validation'
        (validation / 'matlab-data').mkdir(parents=True)
        (validation / 'matlab-data' / 'old.mat').write_text('old\n')
        start_in_a_repository(tmp_path, monkeypatch, output_root=validation)
        [moved] = list(validation.iterdir())
        assert moved.name.startswith('matlab-data.superseded-') and (moved / 'old.mat').exists()

    def test_a_cpu_sweep_with_no_output_root_named_writes_into_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        rundir = start_in_a_repository(tmp_path, monkeypatch)
        assert conf_lines(rundir)['OUTPUT_ROOT'] == str((tmp_path / 'repository' / 'Validation').resolve())


class TestTheGpuArm:
    """`start --device gpu`, and what the relay does for the RUNDIR it makes."""

    def test_start_records_the_device_and_writes_under_validationgpu(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        conf = conf_lines(rundir)
        assert conf['DEVICE'] == 'gpu'
        # The partition is the host profile's, as `start` read it
        assert conf['GPU_PARTITION'] == TEST_PARTITION
        assert 'ACCOUNT' not in conf
        assert conf['OUTPUT_ROOT'] == str((tmp_path / 'repository' / 'ValidationGPU').resolve())
        # The tables are built, as for a CPU sweep, unless --no-tables
        assert conf['TABLES'] == '1'

    def test_no_tables_still_turns_the_tables_off(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu', no_tables=True)
        assert conf_lines(rundir)['TABLES'] == '0'

    @pytest.mark.parametrize('through_a_link', [False, True], ids=['named', 'through-a-link'])
    def test_a_gpu_sweep_refuses_to_write_into_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, through_a_link: bool
    ):
        validation = tmp_path / 'repository' / 'Validation'
        (validation / 'python-data').mkdir(parents=True)
        (validation / 'python-data' / 'cpu.npz').write_text('the CPU capture\n')
        named = validation
        if through_a_link:
            named = tmp_path / 'a-link'
            named.symlink_to(validation)
        with pytest.raises(SystemExit, match='does not write into Validation'):
            start_in_a_repository(tmp_path, monkeypatch, device='gpu', output_root=named)
        assert not (tmp_path / 'rundir').exists()
        assert [path.name for path in validation.iterdir()] == ['python-data']

    def test_the_gpu_output_roots_old_captures_move_aside(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        root = tmp_path / 'repository' / 'ValidationGPU'
        moved = ('python-data', 'matlab-data', 'python-plots', 'matlab-plots', 'python-text', 'matlab-text')
        for name in (*moved, 'figureComparison', 'corpus'):
            (root / name).mkdir(parents=True)
            (root / name / 'old').write_text('old\n')
        start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        names = sorted(path.name.split('-2')[0] for path in root.iterdir())
        assert names == [
            'corpus',
            'figureComparison.superseded',
            'matlab-data.superseded',
            'matlab-plots.superseded',
            'matlab-text.superseded',
            'python-data.superseded',
            'python-plots.superseded',
            'python-text.superseded',
        ]

    def test_keep_captures_leaves_them(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        root = tmp_path / 'gpu-output'
        (root / 'python-data').mkdir(parents=True)
        (root / 'python-data' / 'old').write_text('old\n')
        start_in_a_repository(tmp_path, monkeypatch, device='gpu', output_root=root, keep_captures=True)
        assert [path.name for path in root.iterdir()] == ['python-data']

    def test_a_named_gpu_output_roots_captures_move_aside_too(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        root = tmp_path / 'gpu-output'
        (root / 'python-data').mkdir(parents=True)
        (root / 'python-data' / 'old').write_text('old\n')
        start_in_a_repository(tmp_path, monkeypatch, device='gpu', output_root=root)
        [moved] = list(root.iterdir())
        assert moved.name.startswith('python-data.superseded-')

    def test_a_gpu_array_names_the_partition_and_a_gpu_and_no_node_to_keep_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        owed = [owed_task('a/one.py', 8, 43200), owed_task('a/top.py', 48, 86400, side='matlab')]
        commands = submitted_commands(tmp_path, monkeypatch, owed, device='gpu')
        assert len(commands) == 2
        for command in commands:
            assert f'--partition={TEST_PARTITION}' in command and '--gres=gpu:1' in command, command
            assert '--job-name=spintropy-oneoff-gpu' in command, command
            assert not [word for word in command if word.startswith('--exclude')], command
        # The cores, the memory a core and the time are the CPU arm's
        by_cores = {int(word.split('=')[1]): command for command in commands for word in command if 'cpus-per' in word}
        assert '--mem-per-cpu=5300M' in by_cores[8] and '--time=12:10:00' in by_cores[8]
        assert '--mem-per-cpu=5077M' in by_cores[48] and '--time=24:10:00' in by_cores[48]

    def test_at_most_36_gpu_tasks_are_in_flight(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        assert sweep.MAX_GPU_JOBS == 36
        owed = [owed_task(f'a/{n}.py', 1, 900) for n in range(40)]
        [command] = submitted_commands(tmp_path, monkeypatch, owed, device='gpu')
        assert '--array=0-35' in command
        # Thirty-four already in the queue leave room for two
        (tmp_path / 'second').mkdir()
        live = {f'41_{n}': 1 for n in range(34)}
        [command] = submitted_commands(tmp_path / 'second', monkeypatch, owed, live=live, device='gpu')
        assert '--array=0-1' in command
        (tmp_path / 'third').mkdir()
        live = {f'41_{n}': 1 for n in range(36)}
        assert submitted_commands(tmp_path / 'third', monkeypatch, owed, live=live, device='gpu') == []

    def test_the_partition_is_the_host_profiles(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, runtime_table({'a/fast.py': 'seconds'}))
        hosts = tmp_path / 'tree' / 'scripts' / 'hosts'
        hosts.mkdir()
        (hosts / 'testhost.sh').write_text(
            'HOST_SLURM_GPU_PARTITION="${HOST_SLURM_GPU_PARTITION:-gpu-part-of-the-profile}"\n'
        )
        monkeypatch.delenv('HOST_SLURM_GPU_PARTITION', raising=False)
        monkeypatch.setenv('HOST_PROFILE', 'testhost')
        assert sweep_copy.gpu_partition() == 'gpu-part-of-the-profile'
        # A host whose profile names none cannot run a GPU sweep
        monkeypatch.setenv('HOST_PROFILE', 'none')
        with pytest.raises(SystemExit, match='names no GPU partition'):
            sweep_copy.gpu_partition()

    def test_a_gpu_start_on_a_cpu_sweeps_rundir_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output')
        with pytest.raises(SystemExit, match='is a cpu sweep'):
            start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        assert 'DEVICE' not in conf_lines(rundir)

    def test_a_gpu_sweep_resumes_without_the_option(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        relays: list[Path] = []
        monkeypatch.setattr(sweep, 'queue_relay', lambda rundir, begin: relays.append(rundir))
        args = argparse.Namespace(rundir=rundir, **NEW_START_DEFAULTS)
        sweep.command_start(args)
        assert relays == [rundir]


class TestTheForceList:
    """`start --force-gpu FILE`: the examples whose Python side forces the GPU."""

    def test_the_list_is_copied_into_the_rundir_and_named_in_the_conf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        force = tmp_path / 'lists' / 'force.txt'
        force.parent.mkdir()
        force.write_text('\n  a/b.py  \n\n')
        monkeypatch.chdir(tmp_path)
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu', force_gpu=Path('lists/force.txt'))
        conf = conf_lines(rundir)
        assert conf['FORCE_GPU_LIST'] == str(rundir / 'force_gpu.txt')
        assert conf['FORCE_GPU_SOURCE'] == str(force.resolve())
        assert (rundir / 'force_gpu.txt').read_text() == 'a/b.py\n'

    def test_a_gpu_sweep_with_no_list_names_none(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        assert 'FORCE_GPU_LIST' not in conf_lines(rundir) and not (rundir / 'force_gpu.txt').exists()

    @pytest.mark.parametrize(
        ('text', 'reason'),
        [('a/b.py\nc/d.py\n', 'does not hold'), ('\n', 'names no example'), (None, 'is missing')],
        ids=['a-name-outside-the-plan', 'an-empty-list', 'no-file'],
    )
    def test_a_bad_list_is_refused_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str | None, reason: str
    ):
        force = tmp_path / 'force.txt'
        if text is not None:
            force.write_text(text)
        with pytest.raises(SystemExit, match=reason):
            start_in_a_repository(tmp_path, monkeypatch, device='gpu', force_gpu=force)
        assert not (tmp_path / 'rundir').exists()

    def test_the_list_needs_a_gpu_sweep(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        force = tmp_path / 'force.txt'
        force.write_text('a/b.py\n')
        with pytest.raises(SystemExit, match='--force-gpu needs --device gpu'):
            start_in_a_repository(tmp_path, monkeypatch, force_gpu=force)
        assert not (tmp_path / 'rundir').exists()


class TestTheRelayOfAGpuSweep:
    """The relay builds a GPU sweep's runtime tables under its output root,
    never Validation/'s, tells submit_owed the device, and keeps the GPU facts
    of each fragment in gpu.tsv."""

    def relay(
        self, rundir: Path, monkeypatch: pytest.MonkeyPatch, **conf_more: str
    ) -> tuple[list[tuple[list[str], dict[str, object]]], list[str]]:
        """One relay run over a RUNDIR whose example has settled on both
        sides, with the queue empty and this added to its conf; each builder
        it ran, with the keyword arguments `run` was given, and the device of
        each call of submit_owed."""
        # An example settled on both sides, whose template is staged
        write_plan(rundir)
        sweep.append_tsv(
            rundir / 'attempts.tsv',
            sweep.ATTEMPT_FIELDS,
            [attempt('python', 'PASS', 1), attempt('matlab', 'PASS', 1, task='2_0')],
        )
        (rundir / 'template.complete').write_text('-\n')
        conf = {'TEMPLATE': str(rundir / 'template'), 'TABLES': '1', 'COMMIT': '-', 'MIRROR_HEAD': '-', **conf_more}
        builds: list[tuple[list[str], dict[str, object]]] = []
        devices: list[str] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            assert command[1].endswith('_runtimes.py'), command
            builds.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0, stdout='', stderr='')

        def fake_submit(
            rundir: Path, owed: list[dict[str, object]], live: dict[str, int], conf: dict[str, str] | None = None
        ) -> int:
            devices.append((conf or {}).get('DEVICE', 'cpu'))
            return 0

        # No table variable inherited, and stand-ins for the guard, the queue, a halt, the submissions and the builders
        for variable in ('SPINTROPY_RUNTIME_TABLE', 'MATLAB_RUNTIME_TABLE'):
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setattr(sweep, 'tree_is_safe', lambda rundir, conf: None)
        monkeypatch.setattr(sweep, 'live_tasks', lambda *names: {})
        monkeypatch.setattr(sweep, 'halt', lambda rundir, reason: pytest.fail(f'halted: {reason}'))
        monkeypatch.setattr(sweep, 'submit_owed', fake_submit)
        monkeypatch.setattr(sweep, 'run', fake_run)
        sweep.relay_once(rundir, conf)
        return builds, devices

    def test_a_gpu_sweeps_tables_are_built_under_its_output_root(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        output = tmp_path / 'ValidationGPU'
        builds, devices = self.relay(tmp_path, monkeypatch, DEVICE='gpu', OUTPUT_ROOT=str(output))
        assert devices == ['gpu']
        tables = {}
        for command, kwargs in builds:
            environment = kwargs['env']
            # The builder keeps the relay's own environment beside the variable
            assert environment['PATH'] == os.environ['PATH']
            named = {name: environment.get(name) for name in ('SPINTROPY_RUNTIME_TABLE', 'MATLAB_RUNTIME_TABLE')}
            tables[Path(command[1]).name] = named
        assert tables == {
            'example_runtimes.py': {
                'SPINTROPY_RUNTIME_TABLE': str(output / 'spintropy_runtimes.tsv'),
                'MATLAB_RUNTIME_TABLE': None,
            },
            'matlab_runtimes.py': {
                'SPINTROPY_RUNTIME_TABLE': None,
                'MATLAB_RUNTIME_TABLE': str(output / 'matlab_runtimes.tsv'),
            },
        }
        # A builder writes its table beside a temporary file, in a directory that must be there
        assert output.is_dir()

    def test_a_cpu_sweeps_builders_are_given_no_environment(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        builds, devices = self.relay(tmp_path, monkeypatch, OUTPUT_ROOT=str(tmp_path / 'output'))
        assert devices == ['cpu']
        assert sorted(Path(command[1]).name for command, _ in builds) == ['example_runtimes.py', 'matlab_runtimes.py']
        assert [kwargs for _, kwargs in builds] == [{}, {}]

    def test_a_gpu_sweep_with_tables_off_builds_none(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        builds, _ = self.relay(tmp_path, monkeypatch, DEVICE='gpu', OUTPUT_ROOT=str(tmp_path / 'out'), TABLES='0')
        assert builds == []

    def test_the_gpu_facts_of_a_fragment_are_kept_in_gpu_tsv(self, tmp_path: Path):
        path = fragment(tmp_path, '7_0', job='4100007', node='cg07', **GPU_FACTS)
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert not path.exists()
        assert (tmp_path / 'gpu.tsv').read_text().splitlines()[0].split('\t') == [
            'task',
            'side',
            'example',
            'attempt',
            'job',
            'node',
            'status',
            'gpu_name',
            'gpu_samples',
            'gpu_util_max',
            'gpu_peak_mib',
            'gpu_forced',
            'gpu_backend',
            'gpu_line',
        ]
        [kept] = sweep.read_tsv(tmp_path / 'gpu.tsv')
        identity = {'task': '7_0', 'side': 'python', 'example': 'a/b.py', 'attempt': '1'}
        facts = {key: value for key, value in GPU_FACTS.items() if key != 'device'}
        assert kept == {**identity, 'job': '4100007', 'node': 'cg07', 'status': 'PASS', **facts}
        # attempts.tsv keeps the columns it had
        assert (tmp_path / 'attempts.tsv').read_text().splitlines()[0].split('\t') == list(ATTEMPT_COLUMNS)

    def test_a_cpu_fragment_leaves_no_gpu_tsv(self, tmp_path: Path):
        fragment(tmp_path, '7_0', job='4100007', node='cn001')
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert not (tmp_path / 'gpu.tsv').exists()
        assert (tmp_path / 'attempts.tsv').read_text().splitlines()[0].split('\t') == list(ATTEMPT_COLUMNS)

    def test_a_fragment_is_kept_once_in_each_file(self, tmp_path: Path):
        # A run that died after gpu.tsv and before attempts.tsv left the fragment behind
        fragment(tmp_path, '7_0', **GPU_FACTS)
        row = {field: '' for field in sweep.GPU_FIELDS}
        sweep.append_tsv(tmp_path / 'gpu.tsv', sweep.GPU_FIELDS, [{**row, 'task': '7_0', 'gpu_name': 'kept before'}])
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert [kept['gpu_name'] for kept in sweep.read_tsv(tmp_path / 'gpu.tsv')] == ['kept before']
        assert [kept['task'] for kept in sweep.read_tsv(tmp_path / 'attempts.tsv')] == ['7_0']

    def test_a_matlab_sides_python_only_facts_are_empty(self, tmp_path: Path):
        facts = {key: value for key, value in GPU_FACTS.items() if key not in ('gpu_backend', 'gpu_line')}
        fragment(tmp_path, '8_0', **facts)
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        [kept] = sweep.read_tsv(tmp_path / 'gpu.tsv')
        assert (kept['gpu_backend'], kept['gpu_line'], kept['gpu_peak_mib']) == ('', '', '30123')


#: attempts.tsv's columns as they were before the GPU arm, typed here and not read from the script.
ATTEMPT_COLUMNS = (
    'task',
    'side',
    'example',
    'stage',
    'attempt',
    'cores',
    'timeout_s',
    'status',
    'started',
    'resolved',
    'job',
    'node',
    'commit_start',
    'src_dirty_start',
    'src_check',
    'commit',
    'src_dirty',
    'row',
)


class TestThePlanOfAGpuSweep:
    """`plan --device gpu` prints where the arrays go and, on a partition that
    allocates its nodes whole, what the sweep reserves at a node a job."""

    def plan(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        device: str,
        gpu_partition: str | None = None,
    ) -> str:
        """What `plan` prints for one 2-core seconds example on this device."""
        planned = sweep.PlanRow(
            'a/b.py', 'seconds', 2, {'python': 900, 'matlab': 3600}, {'python': 3600, 'matlab': 10800}
        )
        lists = {tier: (['a/b.py'] if tier == 'seconds' else []) for tier in sweep.TIERS}
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'plan_rows', lambda lists: [planned])
        # A GPU plan's partition and nodes are scripted; a CPU plan must not ask for the partition
        if device == 'gpu':
            monkeypatch.setattr(sweep, 'gpu_partition', lambda: TEST_PARTITION)
            monkeypatch.setattr(sweep, 'whole_node_cpus', lambda partition: 48 if partition == TEST_PARTITION else 64)
        else:
            monkeypatch.setattr(sweep, 'gpu_partition', lambda: pytest.fail('a CPU plan asked for the GPU partition'))
        arguments = argparse.Namespace(
            only='seconds',
            examples=None,
            verbose=False,
            include_infeasible=False,
            sizes=None,
            device=device,
            gpu_partition=gpu_partition,
            sides=None,
        )
        sweep.command_plan(arguments)
        return capsys.readouterr().out

    def test_a_gpu_plan_prints_the_partition_and_the_whole_node_reservation(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        printed = self.plan(monkeypatch, capsys, 'gpu')
        assert f'device  : gpu, on partition {TEST_PARTITION} with --gres=gpu:1, at most 36 tasks in flight' in printed
        # By its own 2 cores: 2 x (1500 + 4200) / 3600 = 3.2 core-hours. By the node: 48 x 5700 / 3600 = 76,
        # and with the retries at each cap, 48 x (4200 + 11400) / 3600 = 208 more
        assert 'reserved: 3 core-hours' in printed
        assert 'whole nodes of 48 CPUs' in printed
        assert '76 core-hours for the first wave' in printed and '284 with each retry at the cap' in printed

    def test_a_gpu_plan_of_a_named_partition_prints_that_one(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        printed = self.plan(monkeypatch, capsys, 'gpu', gpu_partition='another-part')
        assert 'device  : gpu, on partition another-part with' in printed
        # 64 CPUs a node there: 64 x 5700 / 3600 = 101.3
        assert 'whole nodes of 64 CPUs' in printed and '101 core-hours for the first wave' in printed

    def test_a_partition_is_refused_for_a_cpu_plan(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        with pytest.raises(SystemExit, match='--gpu-partition needs --device gpu'):
            self.plan(monkeypatch, capsys, 'cpu', gpu_partition='another-part')

    def test_a_cpu_plan_prints_none_of_it(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
        printed = self.plan(monkeypatch, capsys, 'cpu')
        assert 'reserved: 3 core-hours' in printed
        assert 'device' not in printed and 'whole nodes' not in printed

    @pytest.mark.parametrize(
        ('listed', 'expected'),
        [('48|EXCLUSIVE\n', 48), ('48|NO\n', None), ('48|EXCLUSIVE\n64+|EXCLUSIVE\n', 64)],
        ids=['whole-nodes', 'shared-nodes', 'the-largest-node'],
    )
    def test_whole_nodes_are_read_from_sinfo(self, monkeypatch: pytest.MonkeyPatch, listed: str, expected: int | None):
        asked: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            asked.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=listed, stderr='')

        monkeypatch.setattr(sweep, 'run', fake_run)
        assert sweep.whole_node_cpus(TEST_PARTITION) == expected
        assert asked == [['sinfo', '-h', '-p', TEST_PARTITION, '-o', '%c|%h']]

    def test_a_partition_sinfo_cannot_describe_stops_the_plan(self, monkeypatch: pytest.MonkeyPatch):
        failed = subprocess.CompletedProcess(['sinfo'], 1, stdout='', stderr='invalid partition')
        monkeypatch.setattr(sweep, 'run', lambda command, **kwargs: failed)
        with pytest.raises(SystemExit, match='sinfo could not describe'):
            sweep.whole_node_cpus(TEST_PARTITION)


class TestTheHeldOutExamplesAListNames:
    """`--include-infeasible`: an example of infeasible.txt runs when
    `--examples` names it, and only then."""

    TIERS = {'a/fast.py': 'seconds', 'b/held_out.py': 'hours', 'b/also_held.py': 'hours'}

    def tree(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: list[str]) -> tuple[types.ModuleType, Path]:
        """The sweep in a tree whose hold-out list holds two examples, and a list naming these."""
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, runtime_table(self.TIERS))
        (tmp_path / 'tree' / 'Validation' / 'corpus' / 'infeasible.txt').write_text(
            'example\twhy\nb/held_out.py\tnever finishes\nb/also_held.py\tnever finishes either\n'
        )
        examples = tmp_path / 'examples.txt'
        examples.write_text(''.join(f'{name}\n' for name in named))
        return sweep_copy, examples

    def test_a_named_held_out_example_is_planned(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        sweep_copy, examples = self.tree(tmp_path, monkeypatch, ['a/fast.py', 'b/held_out.py'])
        lists = sweep_copy.derive_lists(set(sweep_copy.TIERS), examples, include_infeasible=True)
        # The held-out example the list does not name stays out
        assert lists == {'seconds': ['a/fast.py'], 'minutes': [], 'hours': ['b/held_out.py'], 'unknown': []}

    def test_without_the_option_a_named_held_out_example_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sweep_copy, examples = self.tree(tmp_path, monkeypatch, ['a/fast.py', 'b/held_out.py'])
        with pytest.raises(SystemExit, match=r"held out: \['b/held_out.py'\]"):
            sweep_copy.derive_lists(set(sweep_copy.TIERS), examples)

    def test_the_option_is_refused_without_a_list(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        sweep_copy, _ = self.tree(tmp_path, monkeypatch, [])
        with pytest.raises(SystemExit, match='--include-infeasible needs --examples'):
            sweep_copy.derive_lists(set(sweep_copy.TIERS), None, include_infeasible=True)
        # With neither, the corpus is planned less both held-out examples
        lists = sweep_copy.derive_lists(set(sweep_copy.TIERS), None)
        assert lists == {'seconds': ['a/fast.py'], 'minutes': [], 'hours': [], 'unknown': []}

    def test_plan_and_start_pass_the_option_on(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        seen: list[tuple[object, bool]] = []

        def fake_lists(only: set[str], examples: Path | None, include_infeasible: bool = False) -> dict[str, list[str]]:
            seen.append((examples, include_infeasible))
            return {tier: [] for tier in sweep.TIERS}

        monkeypatch.setattr(sweep, 'derive_lists', fake_lists)
        monkeypatch.setattr(sweep, 'queued', lambda names: [])
        named = tmp_path / 'examples.txt'
        common = {**NEW_START_DEFAULTS, 'only': 'hours', 'examples': named, 'include_infeasible': True}
        plan_only = {key: value for key, value in common.items() if key not in ('force_gpu', 'account')}
        sweep.command_plan(argparse.Namespace(verbose=False, **plan_only))
        start = argparse.Namespace(
            rundir=tmp_path / 'rundir',
            output_root=tmp_path / 'output',
            no_tables=True,
            keep_captures=False,
            priority=None,
            **common,
        )
        with pytest.raises(SystemExit, match='nothing selected'):
            sweep.command_start(start)
        assert seen == [(named, True), (named, True)]


# ---------------------------------------------------------- sizes by hand ---

#: The longest a job may ask for, 7 days, in seconds, and the slack a job adds to its cap.
SEVEN_DAYS_S = 7 * 24 * 3600
SLACK_S = 600


class TestSizesByHand:
    """`--sizes FILE` gives the examples it names their cores and their cap, on
    both sides, and their jobs ask for that cap plus the slack."""

    PLANNED = {'a/b.py', 'c/d.py'}

    def read(self, tmp_path: Path, text: str) -> dict[str, tuple[int, int]]:
        """read_sizes on a file of this text, against a plan of a/b.py and c/d.py."""
        path = tmp_path / 'sizes.tsv'
        path.write_text(text)
        return sweep.read_sizes(path, self.PLANNED)

    def test_the_file_is_read_past_comments_blank_lines_and_a_header(self, tmp_path: Path):
        text = '# escalated by hand\nexample\tcores\tcap_seconds\n\na/b.py\t48\t200000\nc/d.py\t1\t60\n'
        assert self.read(tmp_path, text) == {'a/b.py': (48, 200000), 'c/d.py': (1, 60)}
        assert sweep.read_sizes(None, self.PLANNED) == {}

    def test_the_longest_cap_is_seven_days_less_the_slack(self, tmp_path: Path):
        longest = SEVEN_DAYS_S - SLACK_S
        assert self.read(tmp_path, f'a/b.py\t48\t{longest}\n') == {'a/b.py': (48, longest)}
        with pytest.raises(SystemExit, match='exceeds'):
            self.read(tmp_path, f'a/b.py\t48\t{longest + 1}\n')

    @pytest.mark.parametrize(
        ('text', 'reason'),
        [
            ('x/y.py\t8\t3600\n', 'line 1: x/y.py is not in this plan'),
            ('a/b.py\t8\t3600\n# again\na/b.py\t16\t3600\n', 'line 3: a/b.py is named twice'),
            ('a/b.py\t3\t3600\n', 'not on the ladder'),
            ('a/b.py\t0\t3600\n', 'not on the ladder'),
            ('a/b.py\t8.0\t3600\n', 'not on the ladder'),
            ('a/b.py\t96\t3600\n', 'not on the ladder'),
            ('a/b.py\t8\t0\n', 'not a positive whole number'),
            ('a/b.py\t8\t-3600\n', 'not a positive whole number'),
            ('a/b.py\t8\t3600.5\n', 'not a positive whole number'),
            ('a/b.py\t8\t1h\n', 'not a positive whole number'),
            ('a/b.py\t8\n', 'expected example<TAB>cores<TAB>cap_seconds'),
            ('a/b.py 8 3600\n', 'expected example<TAB>cores<TAB>cap_seconds'),
            ('a/b.py\t8\t3600\textra\n', 'expected example<TAB>cores<TAB>cap_seconds'),
            ('# nothing\n\n', 'names no example'),
        ],
        ids=[
            'a-name-outside-the-plan',
            'a-name-twice',
            'cores-between-rungs',
            'no-cores',
            'cores-with-a-point',
            'cores-above-the-ladder',
            'a-cap-of-zero',
            'a-negative-cap',
            'a-cap-with-a-point',
            'a-cap-with-a-unit',
            'two-fields',
            'spaces-for-tabs',
            'four-fields',
            'no-example',
        ],
    )
    def test_a_bad_file_is_refused(self, tmp_path: Path, text: str, reason: str):
        with pytest.raises(SystemExit, match=re.escape(reason)):
            self.read(tmp_path, text)

    def test_a_missing_file_is_refused(self, tmp_path: Path):
        with pytest.raises(SystemExit, match='is missing'):
            sweep.read_sizes(tmp_path / 'absent.tsv', self.PLANNED)

    def test_a_named_example_gets_its_cores_and_both_sides_its_cap(self):
        plan = [
            sweep.PlanRow('a/b.py', 'seconds', 2, {'python': 900, 'matlab': 3600}, {'python': 3600, 'matlab': 10800}),
            sweep.PlanRow('c/d.py', 'hours', 8, {'python': 43200, 'matlab': 86400}, {'python': 43200, 'matlab': 86400}),
        ]
        changed = sweep.apply_sizes(plan, {'c/d.py': (48, 200000)})
        assert len(changed) == 1 and changed[0].startswith('c/d.py: 8 -> 48 cores')
        untouched, sized = plan
        assert (untouched.size, untouched.budget['matlab'], untouched.sized) == (2, 3600, False)
        assert (sized.size, sized.sized) == (48, True)
        assert sized.caps == sized.budget == {'python': 200000, 'matlab': 200000}
        # A sized example's job asks for its cap itself; any other, for the band that holds its budget
        assert sized.band(200000) == 200000 and untouched.band(1000) == 3600
        # The reservation counts it so: 48 cores x (200000 + 600) s on each side
        first, retry = sweep.reservation([sized])
        assert first == pytest.approx(2 * 48 * 200600 / 3600) and retry == 0

    def test_plan_prints_each_row_it_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        rows = TestOneExampleFromTheTablesToTheQueue.ROWS
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
        lists = {name: (['a/b.py'] if name == 'hours' else []) for name in sweep.TIERS}
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        sizes = tmp_path / 'sizes.tsv'
        sizes.write_text('a/b.py\t48\t200000\n')
        arguments = argparse.Namespace(
            only='hours',
            examples=None,
            verbose=True,
            include_infeasible=False,
            sizes=sizes,
            device='cpu',
            gpu_partition=None,
            sides=None,
        )
        sweep.command_plan(arguments)
        printed = capsys.readouterr().out
        assert f'by hand : 1 example(s) sized by {sizes}' in printed
        assert 'a/b.py: 8 -> 48 cores' in printed and '-> 200000 s for both sides' in printed
        assert 'sizes   : 1 at 48' in printed
        # 200000 s is 3333 min: a band of its own, on both sides
        assert 'bands   : matlab 3333 min: 1, python 3333 min: 1' in printed
        assert "hours     48  {'python': 200000, 'matlab': 200000}  {'python': 200000, 'matlab': 200000}" in printed

    def test_start_freezes_the_sizes_and_the_jobs_ask_for_the_cap_itself(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sizes = tmp_path / 'sizes.tsv'
        sizes.write_text('# the PI escalates it\na/b.py\t48\t200000\n')
        rundir = start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', sizes=sizes)
        [planned] = sweep.read_tsv(rundir / 'plan.tsv')
        assert (planned['size'], planned['budget_python'], planned['budget_matlab']) == ('48', '200000', '200000')
        assert (planned['cap_python'], planned['cap_matlab']) == ('200000', '200000')
        assert conf_lines(rundir)['SIZES_SOURCE'] == str(sizes.resolve())
        assert sweep.read_tsv(rundir / 'sizes.tsv') == [{'example': 'a/b.py', 'cores': '48', 'cap_seconds': '200000'}]
        owed = sweep.assess(rundir)['owed']
        assert {(task['side'], task['cores'], task['timeout_s'], task['band']) for task in owed} == {
            ('python', 48, 200000, 200000),
            ('matlab', 48, 200000, 200000),
        }
        commands = submitted_commands(rundir, monkeypatch, owed)
        assert len(commands) == 2
        for command in commands:
            # 200000 + 600 s is 55 h 43 min 20 s, which no band gives
            assert '--time=55:43:20' in command and '--cpus-per-task=48' in command, command

    def test_a_cap_below_a_band_is_asked_for_exactly_and_only_for_the_named_example(self, tmp_path: Path):
        plan = ('example', 'tier', 'size', 'budget_python', 'budget_matlab', 'cap_python', 'cap_matlab')
        rows = [
            row(
                example='a/b.py',
                tier='seconds',
                size=1,
                budget_python=5000,
                budget_matlab=5000,
                cap_python=10800,
                cap_matlab=10800,
            ),
            row(
                example='c/d.py',
                tier='seconds',
                size=8,
                budget_python=5000,
                budget_matlab=5000,
                cap_python=5000,
                cap_matlab=5000,
            ),
        ]
        sweep.append_tsv(tmp_path / 'plan.tsv', plan, rows)
        sweep.append_tsv(tmp_path / 'sizes.tsv', sweep.SIZE_FIELDS, [row(example='c/d.py', cores=8, cap_seconds=5000)])
        bands = {(task['example'], task['band']) for task in sweep.assess(tmp_path)['owed']}
        # 5000 s falls in the 3-hour band; the sized example asks for 5000 s
        assert bands == {('a/b.py', 10800), ('c/d.py', 5000)}

    def test_a_capped_side_still_moves_a_sized_example_up_at_its_cap(self, tmp_path: Path):
        plan = ('example', 'tier', 'size', 'budget_python', 'budget_matlab', 'cap_python', 'cap_matlab')
        sized = row(
            example='a/b.py',
            tier='hours',
            size=8,
            budget_python=18000,
            budget_matlab=18000,
            cap_python=18000,
            cap_matlab=18000,
        )
        sweep.append_tsv(tmp_path / 'plan.tsv', plan, [sized])
        sweep.append_tsv(tmp_path / 'sizes.tsv', sweep.SIZE_FIELDS, [row(example='a/b.py', cores=8, cap_seconds=18000)])
        sweep.append_tsv(tmp_path / 'attempts.tsv', sweep.ATTEMPT_FIELDS, [attempt('python', 'CAPPED', 8, 18000)])
        owed = sweep.assess(tmp_path)['owed']
        assert {(task['side'], task['cores'], task['timeout_s'], task['band']) for task in owed} == {
            ('python', 16, 18000, 18000),
            ('matlab', 16, 18000, 18000),
        }

    def test_a_task_that_names_no_band_takes_the_band_of_its_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        [command] = submitted_commands(tmp_path, monkeypatch, [owed_task('a/b.py', 1, 5000)])
        assert '--time=3:10:00' in command
        (tmp_path / 'second').mkdir()
        [command] = submitted_commands(tmp_path / 'second', monkeypatch, [owed_task('a/b.py', 1, 5000, band=5000)])
        assert '--time=1:33:20' in command

    @pytest.mark.parametrize('text', ['x/y.py\t8\t3600\n', 'a/b.py\t8\t999999\n'], ids=['outside-the-plan', 'too-long'])
    def test_start_refuses_a_bad_file_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
    ):
        sizes = tmp_path / 'sizes.tsv'
        sizes.write_text(text)
        with pytest.raises(SystemExit, match='sizes.tsv line 1'):
            start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', sizes=sizes)
        assert not (tmp_path / 'rundir').exists()

    def test_a_start_with_no_sizes_leaves_no_copy_of_an_earlier_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # A start that stopped part-way left its copy; the next start names no file
        rundir = tmp_path / 'rundir'
        rundir.mkdir()
        sweep.append_tsv(rundir / 'sizes.tsv', sweep.SIZE_FIELDS, [row(example='a/b.py', cores=48, cap_seconds=200000)])
        start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output')
        assert not (rundir / 'sizes.tsv').exists()
        assert {task['band'] for task in sweep.assess(rundir)['owed']} == {43200, 86400}


class TestTheAccountAndThePartitionAreTheRundirs:
    """`start --account NAME` and `start --device gpu --gpu-partition NAME`:
    recorded in oneoff.conf, and used by every later submission of the RUNDIR,
    whatever the relay's environment says. Without them, nothing is recorded
    or passed for the account, and the partition is the host profile's."""

    @staticmethod
    def relay_command(rundir: Path, monkeypatch: pytest.MonkeyPatch, begin: str | None = '5minutes') -> list[str]:
        """The submit.sh command line queue_relay runs for this RUNDIR, with no relay waiting."""
        commands: list[list[str]] = []

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(
                command, 0, stdout='' if command[0] == 'squeue' else '4100009\n', stderr=''
            )

        monkeypatch.setattr(sweep, 'run', fake_run)
        monkeypatch.setattr(sweep, 'PROJDIR', rundir.parent)
        # The script's own, whatever stand-in a `start` of this test put in its place
        QUEUE_RELAY(rundir, begin)
        [submission] = [command for command in commands if command[0] == 'bash']
        return submission

    def test_a_relay_of_a_sweep_with_no_account_is_submitted_as_it_always_was(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # A conf that names no ACCOUNT
        rundir = tmp_path / 'rundir'
        rundir.mkdir()
        (rundir / 'oneoff.conf').write_text("COMMIT='-'\nTABLES='1'\n")
        assert self.relay_command(rundir, monkeypatch) == [
            'bash',
            'scripts/submit/slurm/submit.sh',
            '--job-name=spintropy-relay',
            '--dependency=singleton',
            '--cpus-per-task=1',
            '--time=0:30:00',
            '--output=tmp/slurm/oneoff/relay-%j.out',
            '--begin=now+5minutes',
            'scripts/submit/slurm/job.sbatch',
            '--',
            '.venv/bin/python',
            'scripts/oneoff_sweep.py',
            'relay',
            str(rundir),
        ]

    def test_the_account_is_recorded_and_named_on_every_relay(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', account='test-account-0')
        conf = conf_lines(rundir)
        assert conf['ACCOUNT'] == 'test-account-0' and 'DEVICE' not in conf and 'GPU_PARTITION' not in conf
        for begin in (None, '5minutes'):
            command = self.relay_command(rundir, monkeypatch, begin)
            assert [word for word in command if word.startswith(('--account', '-A'))] == ['--account=test-account-0']
            # An sbatch option, before the job script
            assert command.index('--account=test-account-0') < command.index('scripts/submit/slurm/job.sbatch')

    @pytest.mark.parametrize('device', ['cpu', 'gpu'])
    def test_the_account_is_named_on_every_array(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str):
        owed = [owed_task('a/one.py', 8, 43200), owed_task('a/two.py', 1, 900, side='matlab')]
        commands = submitted_commands(
            tmp_path, monkeypatch, owed, device=None if device == 'cpu' else 'gpu', ACCOUNT='test-account-0'
        )
        assert len(commands) == 2
        for command in commands:
            assert [word for word in command if word.startswith(('--account', '-A'))] == ['--account=test-account-0']
            assert command.index('--account=test-account-0') < command.index('scripts/submit/slurm/oneoff.sbatch')
            # The array is otherwise its device's
            assert ('--exclude=cn182' in command) == (device == 'cpu')
            assert (f'--partition={TEST_PARTITION}' in command) == (device == 'gpu')

    def test_a_named_gpu_partition_is_recorded_and_used(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu', gpu_partition='gpua40')
        conf = conf_lines(rundir)
        assert conf['GPU_PARTITION'] == 'gpua40'
        # What the relay does with the recorded conf: the profile is not asked again
        owed = sweep.assess(rundir)['owed']
        commands = submitted_commands(rundir, monkeypatch, owed, **conf)
        assert len(commands) == 2
        for command in commands:
            assert '--partition=gpua40' in command and '--gres=gpu:1' in command, command
            assert f'--partition={TEST_PARTITION}' not in command

    def test_the_recorded_partition_outlives_a_change_of_the_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Recorded from the profile at start; a profile that reads otherwise later changes nothing
        rundir = start_in_a_repository(tmp_path, monkeypatch, device='gpu')
        conf = conf_lines(rundir)
        monkeypatch.setattr(sweep, 'gpu_partition', lambda: 'the-profile-moved')
        [command] = submitted_commands(rundir, monkeypatch, [owed_task('a/b.py', 1, 900)], **conf)
        assert f'--partition={TEST_PARTITION}' in command

    def test_a_gpu_conf_that_names_no_partition_submits_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        with pytest.raises(RuntimeError, match='names no GPU_PARTITION'):
            submitted_commands(tmp_path, monkeypatch, [owed_task('a/b.py', 1, 900)], DEVICE='gpu')
        assert not (tmp_path / 'tasks.tsv').exists()

    def test_a_partition_is_refused_for_a_cpu_sweep(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        with pytest.raises(SystemExit, match='--gpu-partition needs --device gpu'):
            start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', gpu_partition='gpua40')
        assert not (tmp_path / 'rundir').exists()

    @pytest.mark.parametrize(
        'options',
        [{'account': "lu'2026"}, {'account': 'lu 2026'}, {'device': 'gpu', 'gpu_partition': 'gpu a40'}],
        ids=['a-quote-in-the-account', 'a-space-in-the-account', 'a-space-in-the-partition'],
    )
    def test_a_name_the_conf_cannot_hold_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, str]
    ):
        with pytest.raises(SystemExit, match='is not a name of'):
            start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', **options)
        assert not (tmp_path / 'rundir').exists()

    @pytest.mark.parametrize(
        ('started', 'resumed', 'reason'),
        [
            ({}, {'account': 'test-account-0'}, "ACCOUNT='none'"),
            ({'account': 'test-account-0'}, {'account': 'test-account-9'}, "ACCOUNT='test-account-0'"),
            ({'device': 'gpu'}, {'gpu_partition': 'gpua40'}, f"GPU_PARTITION='{TEST_PARTITION}'"),
        ],
        ids=['an-account-for-a-sweep-with-none', 'another-account', 'another-partition'],
    )
    def test_a_resume_that_names_another_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        started: dict[str, str],
        resumed: dict[str, str],
        reason: str,
    ):
        start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', **started)
        with pytest.raises(SystemExit, match=reason):
            start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output', **resumed)

    def test_a_resume_that_names_the_same_or_nothing_goes_on(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        options = {'device': 'gpu', 'gpu_partition': 'gpua40', 'account': 'test-account-0'}
        rundir = start_in_a_repository(tmp_path, monkeypatch, **options)
        before = (rundir / 'oneoff.conf').read_text()
        start_in_a_repository(tmp_path, monkeypatch, **options)
        start_in_a_repository(tmp_path, monkeypatch)
        assert (rundir / 'oneoff.conf').read_text() == before


class TestTheNodesOfTheJobs:
    """The relay keeps each job's node, CPU model and kernel in
    RUNDIR/nodes.tsv, for either device, and attempts.tsv keeps its columns."""

    NODE = {'job': '4100007', 'node': 'cn001', 'started': '2026-11-13T19:00:00+01:00'}

    @pytest.mark.parametrize('gpu_facts', [{}, GPU_FACTS], ids=['cpu', 'gpu'])
    def test_a_fragments_node_is_kept(self, tmp_path: Path, gpu_facts: dict[str, str]):
        said = {'cpu_model': 'AMD EPYC 7413 24-Core Processor', 'kernel': '5.14.0-687.61.1.el9_8.x86_64'}
        fragment(tmp_path, '7_0', **self.NODE, **said, **gpu_facts)
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert (tmp_path / 'nodes.tsv').read_text().splitlines()[0].split('\t') == [
            'task',
            'job',
            'node',
            'cpu_model',
            'kernel',
            'started',
        ]
        assert sweep.read_tsv(tmp_path / 'nodes.tsv') == [{'task': '7_0', **self.NODE, **said}]
        assert (tmp_path / 'attempts.tsv').read_text().splitlines()[0].split('\t') == list(ATTEMPT_COLUMNS)

    def test_a_fragment_that_does_not_say_is_recorded_with_dashes(self, tmp_path: Path):
        # A fragment without the two lines, and one whose lscpu named nothing
        fragment(tmp_path, '7_0', **self.NODE)
        fragment(tmp_path, '8_0', **self.NODE, cpu_model='', kernel='5.14.0')
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        kept = {row['task']: (row['cpu_model'], row['kernel']) for row in sweep.read_tsv(tmp_path / 'nodes.tsv')}
        assert kept == {'7_0': ('-', '-'), '8_0': ('-', '5.14.0')}
        assert sorted(row['task'] for row in sweep.read_tsv(tmp_path / 'attempts.tsv')) == ['7_0', '8_0']

    def test_a_node_is_kept_once(self, tmp_path: Path):
        fragment(tmp_path, '7_0', **self.NODE, cpu_model='the model', kernel='the kernel')
        blank = {field: '' for field in sweep.NODE_FIELDS}
        sweep.append_tsv(tmp_path / 'nodes.tsv', sweep.NODE_FIELDS, [{**blank, 'task': '7_0', 'node': 'kept before'}])
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert [row['node'] for row in sweep.read_tsv(tmp_path / 'nodes.tsv')] == ['kept before']

    def test_a_lost_task_has_no_node(self, tmp_path: Path):
        lost = attempt('python', 'LOST', 1, task='9_0')
        sweep.record(tmp_path, [], [lost])
        assert not (tmp_path / 'nodes.tsv').exists()
        assert [row['task'] for row in sweep.read_tsv(tmp_path / 'attempts.tsv')] == ['9_0']


class TestThePoolsOfTheRuns:
    """The relay keeps the pools each job said its run opened, and
    their seconds, in RUNDIR/pool.tsv, for either device and either side;
    attempts.tsv keeps its columns, and nothing a fragment says of its pools
    changes the attempt recorded."""

    def test_a_fragments_pools_are_kept(self, tmp_path: Path):
        fragment(tmp_path, '7_0', pool_opens='1', pool_s='12.345')
        fragment(tmp_path, '8_0', pool_opens='3', pool_s='15.850', **GPU_FACTS)
        fragment(tmp_path, '9_0', pool_opens='0', pool_s='-')
        # A lost task left no fragment, so it has an attempt and no row here
        lost = attempt('python', 'LOST', 1, task='6_0')
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [lost])
        assert (tmp_path / 'pool.tsv').read_text().splitlines()[0].split('\t') == [
            'task',
            'example',
            'side',
            'device',
            'pool_opens',
            'pool_s',
        ]
        identity = {'example': 'a/b.py', 'side': 'python'}
        assert sweep.read_tsv(tmp_path / 'pool.tsv') == [
            {'task': '7_0', **identity, 'device': 'cpu', 'pool_opens': '1', 'pool_s': '12.345'},
            {'task': '8_0', **identity, 'device': 'gpu', 'pool_opens': '3', 'pool_s': '15.850'},
            {'task': '9_0', **identity, 'device': 'cpu', 'pool_opens': '0', 'pool_s': '-'},
        ]
        assert (tmp_path / 'attempts.tsv').read_text().splitlines()[0].split('\t') == list(ATTEMPT_COLUMNS)
        assert sorted(row['task'] for row in sweep.read_tsv(tmp_path / 'attempts.tsv')) == ['6_0', '7_0', '8_0', '9_0']

    #: (case, the fragment's pool lines, pool_opens and pool_s as kept)
    UNREADABLE: tuple[tuple[str, dict[str, str], tuple[str, str]], ...] = (
        ('a fragment written before the two lines', {}, ('-', '-')),
        ('empty values', {'pool_opens': '', 'pool_s': ''}, ('-', '-')),
        ('seconds that are no number', {'pool_opens': '2', 'pool_s': 'soon'}, ('2', '-')),
        ('a count that is no number', {'pool_opens': 'two', 'pool_s': '1.500'}, ('-', '1.500')),
        ('a value holding a tab', {'pool_opens': '1', 'pool_s': '1.5\t9'}, ('1', '-')),
    )

    @pytest.mark.parametrize(('said', 'kept'), [case[1:] for case in UNREADABLE], ids=[case[0] for case in UNREADABLE])
    def test_what_cannot_be_read_is_a_dash_and_the_attempt_is_what_it_was(
        self, tmp_path: Path, said: dict[str, str], kept: tuple[str, str]
    ):
        # The same fragment with and without its pool lines, in two RUNDIRs
        for rundir, facts in ((tmp_path / 'with', said), (tmp_path / 'without', {})):
            fragment(rundir, '7_0', job='4100007', node='cn001', ended='2026-11-13T19:00:00+01:00', **facts)
            sweep.record(rundir, sweep.collect_fragments(rundir), [])
        [row] = sweep.read_tsv(tmp_path / 'with' / 'pool.tsv')
        assert (row['pool_opens'], row['pool_s']) == kept
        [attempt_with] = sweep.read_tsv(tmp_path / 'with' / 'attempts.tsv')
        [attempt_without] = sweep.read_tsv(tmp_path / 'without' / 'attempts.tsv')
        assert attempt_with == attempt_without
        assert attempt_with['status'] == 'PASS' and attempt_with['row'].startswith('PASS|a/b.py|0|')

    def test_a_fragments_pools_are_kept_once(self, tmp_path: Path):
        # A run that died after pool.tsv and before attempts.tsv left the fragment behind
        # beside one that arrived since
        fragment(tmp_path, '7_0', pool_opens='1', pool_s='2.000')
        fragment(tmp_path, '8_0', pool_opens='1', pool_s='3.000')
        blank = {field: '' for field in sweep.POOL_FIELDS}
        sweep.append_tsv(tmp_path / 'pool.tsv', sweep.POOL_FIELDS, [{**blank, 'task': '7_0', 'pool_s': 'kept before'}])
        sweep.record(tmp_path, sweep.collect_fragments(tmp_path), [])
        assert [row['pool_s'] for row in sweep.read_tsv(tmp_path / 'pool.tsv')] == ['kept before', '3.000']
        assert [row['task'] for row in sweep.read_tsv(tmp_path / 'attempts.tsv')] == ['7_0', '8_0']


class TestTheCpusInFlight:
    """The sweep holds at most 900 of its CPUs in flight, and at most 270 of
    its jobs. The numbers are typed here and not read from the script."""

    @staticmethod
    def tasks_submitted(commands: list[list[str]]) -> int:
        """How many array tasks these submit.sh command lines ask for."""
        sizes = [word.removeprefix('--array=0-') for command in commands for word in command if '--array=' in word]
        return sum(int(size) + 1 for size in sizes)

    def test_an_empty_queue_takes_900_cpus_of_tasks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # Nineteen 48-core tasks are 912 CPUs: eighteen fit under 900
        owed = [owed_task(f'a/{n:02d}.py', 48, 43200) for n in range(19)]
        assert self.tasks_submitted(submitted_commands(tmp_path, monkeypatch, owed)) == 18

    def test_the_cpus_already_in_flight_count(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # 890 CPUs in flight leave room for ten more: one 8-core task, and the 1-core ones after it
        live = {f'1_{n}': 89 for n in range(10)}
        owed = [owed_task('a/big.py', 16, 900), owed_task('a/mid.py', 8, 900), owed_task('a/one.py', 1, 900)]
        owed += [owed_task('a/two.py', 1, 900), owed_task('a/three.py', 1, 900)]
        commands = submitted_commands(tmp_path, monkeypatch, owed, live)
        assert sorted(word for command in commands for word in command if word.startswith('--cpus-per-task=')) == [
            '--cpus-per-task=1',
            '--cpus-per-task=8',
        ]
        assert self.tasks_submitted(commands) == 3

    def test_the_jobs_in_flight_are_270(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # Six 48-core tasks are 288 CPUs; the 264 one-core tasks after them make 270 jobs, on 552 CPUs
        owed = [owed_task(f'a/big{n}.py', 48, 43200) for n in range(6)]
        owed += [owed_task(f'a/{n:03d}.py', 1, 900) for n in range(300)]
        commands = submitted_commands(tmp_path, monkeypatch, owed)
        assert '--array=0-5' in [word for command in commands for word in command if '--cpus-per-task=48' in command]
        assert self.tasks_submitted(commands) == 270


# ------------------------------------------------- the repository watched ---


def git_in(repository: Path, *arguments: str) -> str:
    """git in a scratch repository, with an identity of its own, in the test's
    environment, which the layout fixture clears of the shell's git settings."""
    finished = subprocess.run(
        [
            'git',
            '-c',
            'user.name=test',
            '-c',
            'user.email=test@example.invalid',
            '-c',
            'commit.gpgsign=false',
            *arguments,
        ],
        cwd=repository,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, f'git {arguments} in {repository}: {finished.stderr}'
    return finished.stdout.strip()


def committed_repository(path: Path, files: dict[str, str]) -> Path:
    """A git repository at this path holding these files, committed once."""
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git_in(path, 'init', '-q')
    git_in(path, 'add', '-A')
    git_in(path, 'commit', '-q', '-m', 'the first commit')
    return path


def change_src(repository: Path, committed: bool) -> None:
    """A change to the one file under the repository's src/, left uncommitted or committed."""
    [source] = [path for path in (repository / 'src').rglob('*') if path.is_file()]
    source.write_text(source.read_text() + 'changed\n')
    if committed:
        git_in(repository, 'commit', '-q', '-am', 'a change to src/')


def isolated_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """git reads no configuration but the scratch repositories' own and looks
    for none above tmp_path, and SPINTROPY_REPO starts unset."""
    for name in [name for name in os.environ if name.startswith('GIT_')]:
        monkeypatch.delenv(name)
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    monkeypatch.delenv('SPINTROPY_REPO', raising=False)


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """The layout of the repository these scripts were written in: a harness
    that is a repository of its own, with a src/ directory of its own and a
    clean mirror inside it, and a package checkout beside it, each with one
    file under src/, committed. The sweep's PROJDIR is the harness, and git is
    isolated (isolated_git)."""
    isolated_git(tmp_path, monkeypatch)
    harness = committed_repository(
        tmp_path / 'harness', {'src/linked.txt': 'the harness src/\n', 'README': 'harness\n'}
    )
    committed_repository(harness / 'Spinach-main-live', {'kernel/readme.txt': 'the mirror\n'})
    package = committed_repository(
        tmp_path / 'package', {'src/spintropy/module.py': 'value = 1\n', 'README': 'package\n'}
    )
    monkeypatch.setattr(sweep, 'PROJDIR', harness.resolve())
    return {'harness': harness.resolve(), 'package': package.resolve()}


@pytest.fixture
def published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """The published layout: a harness that is a repository of its own, with a
    clean mirror inside it and no src/ of its own, whose src is a link to
    ../package/src, the src/ of a package checkout beside it; and another
    checkout beside both, for a link that leads elsewhere. Each repository is
    committed, and the link is not. The sweep's PROJDIR is the harness, and git
    is isolated (isolated_git)."""
    isolated_git(tmp_path, monkeypatch)
    package = committed_repository(
        tmp_path / 'package', {'src/spintropy/module.py': 'value = 1\n', 'README': 'package\n'}
    )
    other = committed_repository(tmp_path / 'other', {'src/spintropy/module.py': 'value = 0\n', 'README': 'other\n'})
    harness = committed_repository(tmp_path / 'harness', {'README': 'harness\n'})
    committed_repository(harness / 'Spinach-main-live', {'kernel/readme.txt': 'the mirror\n'})
    (harness / 'src').symlink_to(Path('..') / 'package' / 'src')
    monkeypatch.setattr(sweep, 'PROJDIR', harness.resolve())
    return {'harness': harness.resolve(), 'package': package.resolve(), 'other': other.resolve()}


class TestTheRepositoryWatched:
    """SPINTROPY_REPO names the git repository whose src/ the sweep watches and
    whose commit it records, for a harness that is a repository of its own with
    the package a separate checkout linked at src/. `start` records it in the
    conf with the harness's own commit, the relay reads it from the conf alone,
    and `plan` and `start` refuse a path that cannot be watched: in the
    published layout (the `published` fixture), a harness whose src is a link
    while the variable is unset or names the harness, and a link that leads to
    another checkout's src/ than the one named. Unset or empty, in a harness
    whose src/ is a directory of its own (the `layout` fixture), the conf and
    every git command are what they were: the test of that passes on the
    script as it was before the variable, and pins what it must leave alone.
    The table of guard cases builds its conf by hand, as `start` writes one, in
    the `layout` fixture. git runs for real, in scratch repositories."""

    #: The conf's keys as `start` has always written them for a CPU sweep with no option, typed here.
    TODAYS_KEYS = ['CREATED', 'COMMIT', 'MIRROR_HEAD', 'OUTPUT_ROOT', 'TEMPLATE', 'TABLES']

    def start(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None) -> Path:
        """`start` from the layout's harness of the sweep of one hours example
        (the rows of TestOneExampleFromTheTablesToTheQueue), with the queue
        empty and SPINTROPY_REPO set to value, or unset for None. Returns the
        RUNDIR, resolved."""
        rows = TestOneExampleFromTheTablesToTheQueue.ROWS
        lists = {tier: (['a/b.py'] if tier == 'hours' else []) for tier in sweep.TIERS}
        monkeypatch.setattr(sweep, 'queued', lambda names: [])
        monkeypatch.setattr(sweep, 'queue_relay', lambda rundir, begin: None)
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
        if value is None:
            monkeypatch.delenv('SPINTROPY_REPO', raising=False)
        else:
            monkeypatch.setenv('SPINTROPY_REPO', value)
        settings = {
            'rundir': tmp_path / 'rundir',
            'output_root': tmp_path / 'output',
            'only': 'hours',
            'examples': None,
            'no_tables': False,
            'keep_captures': False,
            'priority': None,
            **NEW_START_DEFAULTS,
        }
        sweep.command_start(argparse.Namespace(**settings))
        return (tmp_path / 'rundir').resolve()

    @staticmethod
    def plan_arguments() -> argparse.Namespace:
        """`plan` of the hours tier, with no other option."""
        return argparse.Namespace(
            only='hours',
            examples=None,
            verbose=False,
            include_infeasible=False,
            sizes=None,
            device='cpu',
            gpu_partition=None,
            sides=None,
        )

    @staticmethod
    def conf_watching(layout: dict[str, Path], watched: str) -> dict[str, str]:
        """A conf as `start` writes one: of a sweep that watches the package's
        src/, which SPINTROPY_REPO named, or the harness's own, when it named
        none."""
        conf = {
            'COMMIT': git_in(layout[watched], 'rev-parse', '--short', 'HEAD'),
            'MIRROR_HEAD': git_in(layout['harness'] / 'Spinach-main-live', 'rev-parse', 'HEAD'),
        }
        if watched == 'package':
            conf['SPINTROPY_REPO'] = str(layout['package'])
        return conf

    #: (case, whose src/ the conf watches, the change made and whether it is committed or None, whether the guard trips)
    CHANGES: tuple[tuple[str, str, tuple[str, bool] | None, bool], ...] = (
        ('named-as-committed', 'package', None, False),
        ('named-an-edit-in-it', 'package', ('package', False), True),
        ('named-a-commit-in-it', 'package', ('package', True), True),
        ('named-an-edit-in-the-harness', 'package', ('harness', False), False),
        ('named-a-commit-in-the-harness', 'package', ('harness', True), False),
        ('unset-as-committed', 'harness', None, False),
        ('unset-an-edit-in-the-harness', 'harness', ('harness', False), True),
        ('unset-a-commit-in-the-harness', 'harness', ('harness', True), True),
        ('unset-an-edit-in-the-package', 'harness', ('package', False), False),
    )

    @pytest.mark.parametrize(
        ('watched', 'change', 'trips'), [case[1:] for case in CHANGES], ids=[case[0] for case in CHANGES]
    )
    def test_the_relay_watches_the_src_of_the_repository_its_conf_names(
        self, tmp_path: Path, layout: dict[str, Path], watched: str, change: tuple[str, bool] | None, trips: bool
    ):
        # A conf that names no repository watches the harness, as it always did
        conf = self.conf_watching(layout, watched)
        if change is not None:
            change_src(layout[change[0]], committed=change[1])
        why = sweep.tree_is_safe(tmp_path, conf)
        assert (why is not None) == trips, why
        if why is not None:
            named = f'src/ of {layout["package"]}' if watched == 'package' else 'src/'
            assert why.startswith(f'{named} differs from {conf["COMMIT"]},'), why

    def test_start_records_the_named_repository_and_the_harnesss_own_commit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        # Named relative to the shell's directory, as a person may write it
        monkeypatch.chdir(published['harness'])
        rundir = self.start(tmp_path, monkeypatch, '../package')
        conf = conf_lines(rundir)
        assert list(conf) == [*self.TODAYS_KEYS, 'SPINTROPY_REPO', 'HARNESS_COMMIT']
        assert conf['SPINTROPY_REPO'] == str(published['package'])
        assert conf['COMMIT'] == git_in(published['package'], 'rev-parse', '--short', 'HEAD')
        assert conf['HARNESS_COMMIT'] == git_in(published['harness'], 'rev-parse', '--short', 'HEAD')
        assert conf['MIRROR_HEAD'] == git_in(published['harness'] / 'Spinach-main-live', 'rev-parse', 'HEAD')

    @pytest.mark.parametrize('relay_environment', [None, 'harness'], ids=['unset', 'naming-the-harness'])
    def test_the_relay_reads_the_repository_from_the_conf_and_never_from_its_environment(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        published: dict[str, Path],
        relay_environment: str | None,
    ):
        rundir = self.start(tmp_path, monkeypatch, str(published['package']))
        # The relay job's own environment names nothing, or another repository
        if relay_environment is None:
            monkeypatch.delenv('SPINTROPY_REPO', raising=False)
        else:
            monkeypatch.setenv('SPINTROPY_REPO', str(published[relay_environment]))
        conf = sweep.read_conf(rundir)
        assert sweep.tree_is_safe(rundir, conf) is None
        # A change in the harness, which has no src/ of its own, is not watched
        readme = published['harness'] / 'README'
        readme.write_text(readme.read_text() + 'changed\n')
        assert sweep.tree_is_safe(rundir, conf) is None
        # A change under the package's src/, made through the link, is
        change_src(published['harness'], committed=False)
        assert str(published['package']) in (sweep.tree_is_safe(rundir, conf) or '')

    @pytest.mark.parametrize('value', [None, ''], ids=['unset', 'empty'])
    def test_unset_or_empty_the_conf_and_every_git_command_are_todays(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], value: str | None
    ):
        real_run = sweep.run
        commands: list[list[str]] = []

        def recording_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return real_run(command, **kwargs)

        monkeypatch.setattr(sweep, 'run', recording_run)
        rundir = self.start(tmp_path, monkeypatch, value)
        conf = conf_lines(rundir)
        assert list(conf) == self.TODAYS_KEYS
        assert conf['COMMIT'] == git_in(layout['harness'], 'rev-parse', '--short', 'HEAD')
        # A relay run, which finds the harness's src/ as it was
        assert sweep.tree_is_safe(rundir, conf) is None
        assert commands == [
            ['git', 'rev-parse', '--short', 'HEAD'],
            ['git', '-C', 'Spinach-main-live', 'rev-parse', 'HEAD'],
            ['git', '--no-optional-locks', '-C', 'Spinach-main-live', 'status', '--porcelain'],
            ['git', '-C', 'Spinach-main-live', 'rev-parse', 'HEAD'],
            ['git', '--no-optional-locks', 'status', '--porcelain', '--', 'src/'],
            ['git', 'diff', '--quiet', conf['COMMIT'], 'HEAD', '--', 'src/'],
        ]

    #: (case, the refusal) of a SPINTROPY_REPO that cannot be watched; `unwatchable` makes each
    UNWATCHABLE = (
        ('not-a-repository', 'is not the root of a git repository'),
        ('below-a-root', 'is not the root of a git repository'),
        ('missing', 'is not the root of a git repository'),
        ('no-commit', 'has no commit'),
        ('no-src', 'has no src/ directory'),
    )

    @staticmethod
    def unwatchable(tmp_path: Path, layout: dict[str, Path], case: str) -> Path:
        """A path of this case: a directory with a src/ that is in no
        repository, a repository's src/ rather than its root, a path that does
        not exist, a repository with a src/ and no commit, and a repository
        with a commit and no src/."""
        if case == 'not-a-repository':
            (tmp_path / 'plain' / 'src').mkdir(parents=True)
            return tmp_path / 'plain'
        if case == 'below-a-root':
            return layout['package'] / 'src'
        if case == 'missing':
            return tmp_path / 'nowhere'
        if case == 'no-commit':
            (tmp_path / 'empty' / 'src').mkdir(parents=True)
            git_in(tmp_path / 'empty', 'init', '-q')
            return tmp_path / 'empty'
        return committed_repository(tmp_path / 'no-src', {'README': 'no src/ here\n'})

    @pytest.mark.parametrize(('case', 'reason'), UNWATCHABLE, ids=[case for case, _ in UNWATCHABLE])
    def test_start_refuses_a_path_it_cannot_watch_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], case: str, reason: str
    ):
        path = self.unwatchable(tmp_path, layout, case)
        with pytest.raises(SystemExit, match=reason):
            self.start(tmp_path, monkeypatch, str(path))
        assert not (tmp_path / 'rundir').exists()

    @pytest.mark.parametrize(('case', 'reason'), UNWATCHABLE, ids=[case for case, _ in UNWATCHABLE])
    def test_plan_refuses_it_before_it_selects_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path], case: str, reason: str
    ):
        monkeypatch.setenv('SPINTROPY_REPO', str(self.unwatchable(tmp_path, layout, case)))
        monkeypatch.setattr(
            sweep,
            'derive_lists',
            lambda only, examples, include_infeasible=False: pytest.fail('plan selected the corpus'),
        )
        with pytest.raises(SystemExit, match=reason):
            sweep.command_plan(self.plan_arguments())

    @staticmethod
    def plan_stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
        """`plan` of the one hours example of TestOneExampleFromTheTablesToTheQueue."""
        rows = TestOneExampleFromTheTablesToTheQueue.ROWS
        lists = {tier: (['a/b.py'] if tier == 'hours' else []) for tier in sweep.TIERS}
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))

    def test_plan_names_no_repository_when_none_is_named(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], layout: dict[str, Path]
    ):
        self.plan_stand_ins(monkeypatch)
        sweep.command_plan(self.plan_arguments())
        assert 'watched' not in capsys.readouterr().out

    def test_plan_names_the_watched_repository(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], published: dict[str, Path]
    ):
        self.plan_stand_ins(monkeypatch)
        monkeypatch.setenv('SPINTROPY_REPO', str(published['package']))
        sweep.command_plan(self.plan_arguments())
        commit = git_in(published['package'], 'rev-parse', '--short', 'HEAD')
        printed = capsys.readouterr().out
        assert f'  watched : src/ of {published["package"]} (SPINTROPY_REPO), now at commit {commit}\n' in printed

    def test_a_resume_that_names_another_repository_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        named_at_start = str(published['package'])
        rundir = self.start(tmp_path, monkeypatch, named_at_start)
        before = (rundir / 'oneoff.conf').read_text()
        with pytest.raises(SystemExit, match=re.escape(f"SPINTROPY_REPO='{named_at_start}'")):
            self.start(tmp_path, monkeypatch, str(published['harness']))
        # The same repository, or none, resumes it, and its conf is as it was
        self.start(tmp_path, monkeypatch, named_at_start)
        self.start(tmp_path, monkeypatch, None)
        assert (rundir / 'oneoff.conf').read_text() == before

    def test_a_resume_that_names_one_for_a_sweep_that_named_none_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: dict[str, Path]
    ):
        rundir = self.start(tmp_path, monkeypatch, None)
        before = (rundir / 'oneoff.conf').read_text()
        with pytest.raises(SystemExit, match=re.escape("SPINTROPY_REPO='none'")):
            self.start(tmp_path, monkeypatch, str(layout['package']))
        # None resumes it, and its conf is as it was
        self.start(tmp_path, monkeypatch, None)
        assert (rundir / 'oneoff.conf').read_text() == before

    def refused_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> tuple[str, str]:
        """What `start` and then `plan` say when each refuses with SPINTROPY_REPO
        set to value (None unsets it); `start` must leave no RUNDIR, and `plan`
        must refuse before it selects anything."""
        with pytest.raises(SystemExit) as start_refused:
            self.start(tmp_path, monkeypatch, value)
        assert not (tmp_path / 'rundir').exists()
        monkeypatch.setattr(
            sweep,
            'derive_lists',
            lambda only, examples, include_infeasible=False: pytest.fail('plan selected the corpus'),
        )
        with pytest.raises(SystemExit) as plan_refused:
            sweep.command_plan(self.plan_arguments())
        return str(start_refused.value), str(plan_refused.value)

    def test_unset_a_harness_whose_src_is_a_link_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        # Behind the link git asked of the harness sees no change, so the guard would never fire
        for message in self.refused_before_anything_is_written(tmp_path, monkeypatch, None):
            assert f'{published["harness"] / "src"} is a link' in message, message
            assert 'set SPINTROPY_REPO to the package checkout' in message, message

    def test_naming_the_harness_whose_src_is_a_link_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        for message in self.refused_before_anything_is_written(tmp_path, monkeypatch, str(published['harness'])):
            assert f'SPINTROPY_REPO names {published["harness"]}, whose src/ is a link' in message, message
            assert 'set SPINTROPY_REPO to the package checkout' in message, message

    def test_naming_the_package_is_accepted_and_its_guard_trips_on_a_change_behind_the_link(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        rundir = self.start(tmp_path, monkeypatch, str(published['package']))
        conf = sweep.read_conf(rundir)
        assert conf['SPINTROPY_REPO'] == str(published['package'])
        assert sweep.tree_is_safe(rundir, conf) is None
        # An edit made through the harness's src, then the same edit committed in the package
        source = published['harness'] / 'src' / 'spintropy' / 'module.py'
        source.write_text(source.read_text() + 'changed\n')
        assert str(published['package']) in (sweep.tree_is_safe(rundir, conf) or '')
        git_in(published['package'], 'commit', '-q', '-am', 'a change behind the link')
        assert str(published['package']) in (sweep.tree_is_safe(rundir, conf) or '')

    def test_a_src_that_leads_to_another_checkout_than_the_one_named_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: dict[str, Path]
    ):
        # The jobs would run the other checkout's code while the guard watched the package
        link = published['harness'] / 'src'
        link.unlink()
        link.symlink_to(Path('..') / 'other' / 'src')
        for message in self.refused_before_anything_is_written(tmp_path, monkeypatch, str(published['package'])):
            assert f'leads to {published["other"] / "src"}, not to its src/' in message, message
            assert 'the guard would watch code the jobs do not run' in message, message


# ---------------------------------------------------------------- the account ---


class TestASweepNeedsAnAccount:
    """`start` refuses, before it writes anything or moves any capture, a sweep
    that no SLURM account would reach submit.sh for: none named with --account
    or recorded in a resumed RUNDIR's conf, and no HOST_SLURM_ACCOUNT in the
    environment or in the host file the host layer reads. It exits non-zero
    when submit.sh refuses the relay anyway. The host layer is the repository's
    own runner_guards.sh and host_profile.sh, in a tree of the sweep's own
    (sweep_in_tree), with no host profile and a host file holding what each
    test writes, or none. The tests that pass on the script as it was before
    the check pin what it must leave alone: an account the host file names is
    found, and a recorded one is enough."""

    #: The conf's keys as `start` has always written them for a CPU sweep with no option, typed here.
    TODAYS_KEYS = ['CREATED', 'COMMIT', 'MIRROR_HEAD', 'OUTPUT_ROOT', 'TEMPLATE', 'TABLES']

    @staticmethod
    def tree(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_file: str | None = None
    ) -> tuple[types.ModuleType, list[Path]]:
        """The sweep in a tree of its own with one seconds example and an empty
        queue, no HOST_SLURM_ACCOUNT in the environment, and a host file of
        these lines, or none. Returns the sweep and the RUNDIRs whose relay its
        stand-in queue_relay was asked for."""
        sweep_copy = sweep_in_tree(tmp_path, monkeypatch, runtime_table({'a/fast.py': 'seconds'}))
        monkeypatch.delenv('HOST_SLURM_ACCOUNT', raising=False)
        host_conf = tmp_path / 'host.conf'
        monkeypatch.setenv('GUARDS_HOST_CONF', str(host_conf))
        if host_file is not None:
            host_conf.write_text(host_file)
        relays: list[Path] = []
        monkeypatch.setattr(sweep_copy, 'queued', lambda names: [])
        monkeypatch.setattr(sweep_copy, 'live_tasks', lambda *names: {})
        monkeypatch.setattr(sweep_copy, 'queue_relay', lambda rundir, begin: relays.append(rundir))
        return sweep_copy, relays

    @staticmethod
    def arguments(tmp_path: Path) -> argparse.Namespace:
        """`start` of the seconds tier into tmp_path/rundir, writing into the tree's Validation/."""
        settings = {
            'rundir': tmp_path / 'rundir',
            'output_root': tmp_path / 'tree' / 'Validation',
            'only': 'seconds',
            'examples': None,
            'no_tables': True,
            'keep_captures': False,
            'priority': None,
            **NEW_START_DEFAULTS,
        }
        return argparse.Namespace(**settings)

    @staticmethod
    def halted_rundir(tmp_path: Path, conf: str) -> Path:
        """A RUNDIR of this conf, halted once, with one finished task that a resume would judge."""
        rundir = tmp_path / 'rundir'
        rundir.mkdir()
        (rundir / 'oneoff.conf').write_text(conf)
        (rundir / 'halted_at.txt').write_text('-\n')
        submitted = dict(
            side='python', example='a/fast.py', stage='1-python-seconds', attempt=1, cores=1, timeout_s=900
        )
        sweep.append_tsv(rundir / 'tasks.tsv', sweep.TASK_FIELDS, [row(task='1_0', **submitted)])
        return rundir

    def test_a_new_sweep_with_no_account_anywhere_is_refused_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sweep_copy, relays = self.tree(tmp_path, monkeypatch)
        captures = tmp_path / 'tree' / 'Validation' / 'python-data'
        captures.mkdir()
        (captures / 'old.npz').write_text('old\n')
        with pytest.raises(SystemExit) as refused:
            sweep_copy.command_start(self.arguments(tmp_path))
        message = str(refused.value)
        # It names both ways to give an account
        assert 'no SLURM account' in message and '--account NAME' in message, message
        assert 'HOST_SLURM_ACCOUNT in scripts/host.conf' in message and 'in the environment' in message, message
        assert not (tmp_path / 'rundir').exists()
        assert (captures / 'old.npz').exists() and not list(captures.parent.glob('python-data.superseded-*'))
        assert relays == []

    def test_an_account_in_the_host_file_is_found_as_submit_sh_finds_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # The environment names none: the host layer reads the host file
        host_file = 'HOST_SLURM_ACCOUNT="${HOST_SLURM_ACCOUNT:-test-account-9}"\n'
        sweep_copy, relays = self.tree(tmp_path, monkeypatch, host_file)
        sweep_copy.command_start(self.arguments(tmp_path))
        rundir = (tmp_path / 'rundir').resolve()
        assert relays == [rundir]
        # The conf records no account, since submit.sh reads the host file itself
        assert list(sweep_copy.read_conf(rundir)) == self.TODAYS_KEYS

    def test_a_resume_with_no_account_anywhere_is_refused_before_it_writes_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sweep_copy, relays = self.tree(tmp_path, monkeypatch)
        rundir = self.halted_rundir(tmp_path, "COMMIT='-'\nTABLES='0'\n")
        with pytest.raises(SystemExit) as refused:
            sweep_copy.command_start(self.arguments(tmp_path))
        message = str(refused.value)
        # Started without --account, it can take none now: the message names the host's account alone
        assert 'no SLURM account' in message and 'HOST_SLURM_ACCOUNT' in message, message
        assert 'scripts/host.conf' in message and 'in the environment' in message, message
        assert '`start --account NAME`' not in message, message
        assert not (rundir / 'resumed.txt').exists() and (rundir / 'halted_at.txt').exists()
        assert relays == []

    def test_a_resume_of_a_sweep_that_recorded_its_account_needs_no_other(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sweep_copy, relays = self.tree(tmp_path, monkeypatch)
        rundir = self.halted_rundir(tmp_path, "COMMIT='-'\nTABLES='0'\nACCOUNT='test-account-0'\n")
        sweep_copy.command_start(self.arguments(tmp_path))
        assert relays == [rundir.resolve()]
        assert (rundir / 'resumed.txt').read_text() == '1_0\n'

    @pytest.mark.parametrize('resuming', [False, True], ids=['a-new-sweep', 'a-resume'])
    def test_start_fails_when_submit_sh_refuses_the_relay_anyway(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resuming: bool
    ):
        # An account is found (the environment's), and submit.sh refuses the relay all the same
        if resuming:
            start_in_a_repository(tmp_path, monkeypatch, output_root=tmp_path / 'output')

        def refusing_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[:2] == ['bash', 'scripts/submit/slurm/submit.sh']:
                return subprocess.CompletedProcess(command, 1, stdout='', stderr='sbatch: error: invalid account\n')
            # squeue lists no relay waiting, and git answers as in start_in_a_repository
            return subprocess.CompletedProcess(command, 0, stdout='' if command[0] == 'squeue' else '4100001\n')

        # A start of the one hours example, in a repository of its own, with the refusing submit.sh
        rows = TestOneExampleFromTheTablesToTheQueue.ROWS
        lists = {tier: (['a/b.py'] if tier == 'hours' else []) for tier in sweep.TIERS}
        (tmp_path / 'repository').mkdir(exist_ok=True)
        monkeypatch.setattr(sweep, 'PROJDIR', tmp_path / 'repository')
        monkeypatch.setattr(sweep, 'run', refusing_run)
        monkeypatch.setattr(sweep, 'queued', lambda names: [])
        monkeypatch.setattr(sweep, 'queue_relay', QUEUE_RELAY)
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({'a/b.py': rows['python']}, {'a/b.py': rows['matlab']}))
        settings = {
            'rundir': tmp_path / 'rundir',
            'output_root': tmp_path / 'output',
            'only': 'hours',
            'examples': None,
            'no_tables': False,
            'keep_captures': False,
            'priority': None,
            **NEW_START_DEFAULTS,
        }

        # It exits non-zero, names the refusal, and leaves the conf it wrote
        with pytest.raises(SystemExit) as stopped:
            sweep.command_start(argparse.Namespace(**settings))
        assert stopped.value.code not in (None, 0)
        message = str(stopped.value)
        assert 'could not be queued' in message and 'not running' in message, message
        assert 'submit.sh exited 1: sbatch: error: invalid account' in message, message
        assert (tmp_path / 'rundir' / 'oneoff.conf').exists()

    @pytest.mark.parametrize(
        ('waiting', 'submitted', 'refusal'),
        [
            ('4100009\n', None, None),
            ('', 0, None),
            ('', 1, 'submit.sh exited 1: sbatch: error: Batch job submission failed'),
        ],
        ids=['a-relay-already-waiting', 'queued', 'refused'],
    )
    def test_queue_relay_returns_why_it_was_refused_and_nothing_otherwise(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        waiting: str,
        submitted: int | None,
        refusal: str | None,
    ):
        rundir = tmp_path / 'rundir'
        rundir.mkdir()
        (rundir / 'oneoff.conf').write_text("COMMIT='-'\nTABLES='1'\n")

        def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[0] == 'squeue':
                return subprocess.CompletedProcess(command, 0, stdout=waiting, stderr='')
            assert submitted is not None, f'a relay was submitted beside one waiting: {command}'
            failed = 'sbatch: error: Batch job submission failed\n' if submitted else ''
            return subprocess.CompletedProcess(
                command, submitted, stdout='' if submitted else '4100010\n', stderr=failed
            )

        monkeypatch.setattr(sweep, 'run', fake_run)
        monkeypatch.setattr(sweep, 'PROJDIR', tmp_path)
        assert QUEUE_RELAY(rundir, '5minutes') == refusal


# ---------------------------------------------------------- one side alone ---

#: The folders of an output root that a sweep's jobs write, which `start` moves
#: aside for a sweep of both sides: typed here, not read from the script.
OUTPUT_FOLDERS = (
    'python-data',
    'matlab-data',
    'python-plots',
    'matlab-plots',
    'python-text',
    'matlab-text',
    'figureComparison',
)
#: Each side's runtime table under an output root, and the script that builds it: typed here.
TABLE_NAME = {'python': 'spintropy_runtimes.tsv', 'matlab': 'matlab_runtimes.tsv'}
BUILDER = {'python': 'scripts/example_runtimes.py', 'matlab': 'scripts/matlab_runtimes.py'}
#: The variables that name the table each builder writes, typed here.
TABLE_VARIABLES = ('SPINTROPY_RUNTIME_TABLE', 'MATLAB_RUNTIME_TABLE')
#: The stage of each side of an hours example, and the time a job of each side of
#: ScriptedSweep's example asks for (its cap, 12 h for Python and a day for
#: MATLAB, plus 10 minutes): typed here.
HOURS_STAGE = {'python': '6-python-hours', 'matlab': '5-matlab-hours'}
HOURS_TIME = {'python': '12:10:00', 'matlab': '24:10:00'}
OTHER_SIDE = {'python': 'matlab', 'matlab': 'python'}
#: The conf's keys as `start` has always written them for a CPU sweep with no option, typed here.
CONF_KEYS = ['CREATED', 'COMMIT', 'MIRROR_HEAD', 'OUTPUT_ROOT', 'TEMPLATE', 'TABLES']
#: The time on every record of a scripted sweep.
SCRIPTED_NOW = '2026-11-21T12:00:00+01:00'


def files_under(root: Path) -> dict[str, bytes]:
    """Every file under root, by its path from root, with its bytes: a folder
    renamed aside, a file rewritten and a file added each change it."""
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob('*')) if path.is_file()}


def line_starting(printed: str, label: str) -> str:
    """The one printed line that starts, after its indent, with this label."""
    [line] = [line for line in printed.splitlines() if line.strip().startswith(label)]
    return line


class ScriptedSweep:
    """One sweep of one hours example (the rows of
    TestOneExampleFromTheTablesToTheQueue: 8 cores, Python capped at 12 h and
    MATLAB at a day), driven through `start`, the relay and `status` as the
    command line drives them, in a repository of its own whose Validation/ and
    ValidationGPU/ each hold an old file in every folder a sweep's jobs write,
    and both runtime tables, the example's row in each at `standing_cores`.

    git, the queue and every submission are scripted: the tree is clean unless
    a test says otherwise (`mirror_status`, `src_status`); the queue holds each
    task submitted until `finish` writes the fragment its job would leave; and
    every submission, staging and build succeeds. A builder does nothing,
    unless `real_builders`: the repository's own is then run on the table its
    environment names, which must be one of this repository's."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        example: str = 'a/b.py',
        standing_cores: int = 8,
        name: str = 'scripted',
    ) -> None:
        self.example = example
        self.home = (tmp_path / name).resolve()
        self.repository = self.home / 'repository'
        self.rundir = self.home / 'rundir'
        self.commands: list[list[str]] = []
        self.in_queue: dict[str, int] = {}
        self.submissions = 0
        self.relay_waiting = False
        self.mirror_status = ''
        self.src_status = ''
        self.real_builders = False
        # An old file in every folder a sweep's jobs write, and both runtime tables, under each output root
        for root in ('Validation', 'ValidationGPU'):
            for folder in OUTPUT_FOLDERS:
                (self.repository / root / folder).mkdir(parents=True)
                (self.repository / root / folder / 'old.txt').write_text(f'the old {folder} of {root}\n')
            for table in TABLE_NAME.values():
                (self.repository / root / table).write_text(
                    f'example\tstatus\tcores\n{example}\tPASS\t{standing_cores}\n'
                )
        # Stand-ins for the commands, the clock, the tier lists, the runtime rows and the host profile
        rows = TestOneExampleFromTheTablesToTheQueue.ROWS
        lists = {tier: ([example] if tier == 'hours' else []) for tier in sweep.TIERS}
        monkeypatch.setenv('USER', 'tester')
        for variable in ('SPINTROPY_RUNTIME_TABLE', 'MATLAB_RUNTIME_TABLE'):
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setattr(sweep, 'PROJDIR', self.repository)
        monkeypatch.setattr(sweep, 'run', self.run)
        monkeypatch.setattr(sweep, 'now', lambda: SCRIPTED_NOW)
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'runtime_rows', lambda: ({example: rows['python']}, {example: rows['matlab']}))
        monkeypatch.setattr(sweep, 'gpu_partition', lambda: TEST_PARTITION)

    def run(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """The stand-in for the script's `run`: git, squeue, submit.sh, the
        staging of the template and the builders, as the class says."""
        words = [str(word) for word in command]
        self.commands.append(words)
        out = ''
        if words[0] == 'git':
            # A commit for rev-parse, and the scripted status of the mirror or of src/
            if 'rev-parse' in words:
                out = '4100001\n'
            elif 'status' in words:
                out = self.mirror_status if 'Spinach-main-live' in words else self.src_status
        elif words[0] == 'squeue':
            # A relay waiting to start; the sweep's tasks, with their CPUs when a name is asked for; no other sweep
            if '-t' in words:
                out = '4199999\n' if self.relay_waiting else ''
            elif '-r' in words:
                out = ''.join(
                    f'{task} {cpus}\n' if '-n' in words else f'{task}\n' for task, cpus in self.in_queue.items()
                )
        elif 'scripts/submit/slurm/submit.sh' in words:
            # Every submission succeeds: an array's tasks join the queue at its cores, and a relay waits to start
            self.submissions += 1
            job = 4200000 + self.submissions
            out = f'{job}\n'
            if 'scripts/submit/slurm/oneoff.sbatch' in words:
                cores = int(next(word.split('=')[1] for word in words if word.startswith('--cpus-per-task=')))
                for index in range(len(Path(words[-1]).read_text().splitlines())):
                    self.in_queue[f'{job}_{index}'] = cores
            else:
                self.relay_waiting = True
        elif words[1:2] == ['scripts/instrument_examples.py']:
            # The staging leaves the template's directory, beside which the relay writes its marker
            Path(words[3]).mkdir(parents=True)
        elif words[1:2] in ([BUILDER['python']], [BUILDER['matlab']]) and self.real_builders:
            # The repository's own builder, run only on a table inside the scripted repository
            environment = kwargs.get('env')
            named = [environment.get(name) for name in TABLE_VARIABLES] if isinstance(environment, dict) else []
            tables = [Path(table) for table in named if table]
            assert tables and all(table.is_relative_to(self.repository) for table in tables), (
                f'{words} would build a table outside the scripted repository'
            )
            return subprocess.run(
                [sys.executable, *words[1:]], cwd=ROOT, env=environment, text=True, capture_output=True, timeout=300
            )
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr='')

    def start(self, **options: object) -> None:
        """`start`, with these options and every other as the command line
        gives it when it is not named."""
        settings: dict[str, object] = {
            'rundir': self.rundir,
            'output_root': None,
            'only': 'hours',
            'examples': None,
            'no_tables': False,
            'keep_captures': False,
            'priority': None,
            **NEW_START_DEFAULTS,
            **options,
        }
        sweep.command_start(argparse.Namespace(**settings))

    def relay(self) -> None:
        """One relay run, as the job that was waiting to start."""
        self.relay_waiting = False
        sweep.command_relay(argparse.Namespace(rundir=self.rundir))

    def status(self) -> None:
        """`status`."""
        sweep.command_status(argparse.Namespace(rundir=self.rundir))

    def finish(self, side: str, status: str) -> str:
        """Write the fragment that the job of this side's task in the queue
        would leave, with this status, and take the task out of the queue.
        Returns the fragment's row, which is what a ledger is owed."""
        [task] = [
            entry
            for entry in sweep.read_tsv(self.rundir / 'tasks.tsv')
            if entry['task'] in self.in_queue and entry['side'] == side
        ]
        del self.in_queue[task['task']]
        device = 'gpu' if 'DEVICE' in conf_lines(self.rundir) else 'cpu'
        line = (
            f'{status}|{self.example}|0|77.7|{task["timeout_s"]}|1234.5|70.0|1|cgroup|oneoff|600.0|'
            f'{task["cores"]}|{device}'
        )
        facts = [f'{key}={task[key]}' for key in ('task', 'side', 'example', 'stage', 'attempt', 'cores', 'timeout_s')]
        if device == 'gpu':
            facts.append('device=gpu')
        flat = self.example.replace('/', '_')
        path = self.rundir / 'frag' / side / f'{flat}.a{task["attempt"]}.{task["task"]}.row'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join([line, *facts]) + '\n')
        return line

    def submitted_tasks(self) -> list[tuple[str, int, str]]:
        """(side, cores, the time asked of sbatch) of each task of each array
        submitted since the commands were last cleared, the side and the cores
        read from the list the job script is given."""
        found = []
        for words in self.commands:
            if 'scripts/submit/slurm/oneoff.sbatch' not in words:
                continue
            time = next(word.split('=')[1] for word in words if word.startswith('--time='))
            for line in Path(words[-1]).read_text().splitlines():
                side, _, _, _, cores, _ = line.split('|')
                found.append((side, int(cores), time))
        return found

    def relays_queued(self) -> int:
        """The relay runs submitted since the commands were last cleared."""
        return sum('scripts/submit/slurm/job.sbatch' in words for words in self.commands)

    def builders_run(self) -> list[str]:
        """The builder of each runtime-table build run since the commands were last cleared."""
        return [words[1] for words in self.commands if words[1:2] in ([BUILDER['python']], [BUILDER['matlab']])]

    def stagings(self) -> list[list[str]]:
        """The stagings of the MATLAB template run since the commands were last cleared."""
        return [words for words in self.commands if words[1:2] == ['scripts/instrument_examples.py']]

    def mirror_commands(self) -> list[list[str]]:
        """The commands that named the mirror since the commands were last cleared."""
        return [words for words in self.commands if 'Spinach-main-live' in words]

    def ledgers(self) -> dict[str, str]:
        """Each stage ledger of the RUNDIR, by its stage."""
        return {path.parent.name: path.read_text() for path in sorted(self.rundir.glob('*/results.txt'))}

    def last_status(self) -> str:
        """What the last relay run that reached its end left in STATUS.txt."""
        return (self.rundir / 'STATUS.txt').read_text()

    def conf_text(self) -> str:
        """oneoff.conf, as written."""
        return (self.rundir / 'oneoff.conf').read_text()


class TestOneSideIsPlanned:
    """`plan --sides python`, or `matlab`, counts and prices the runs of that
    side and none of the other's, and names the examples whose size is not the
    cores of the other side's standing row; `--sides both`, and no --sides,
    prints the plan of both sides as it always was. The example is planned by
    hand: 2 cores, Python budgeted 15 min under a 1-hour cap, MATLAB 1 h under
    a 3-hour cap, and a job asks for its band plus 10 minutes."""

    #: `plan` of both sides of that example on the CPU, typed here from the script as it was before --sides.
    BOTH_SIDES = (
        '1 examples, 2 side-runs\n'
        '  seconds : 1 examples\n'
        '  minutes : 0 examples\n'
        '  hours   : 0 examples\n'
        '  unknown : 0 examples\n'
        '  sizes   : 1 at 2\n'
        '  bands   : matlab 60 min: 1, python 15 min: 1\n'
        '  caps    : matlab 180 min: 1, python 60 min: 1\n'
        '  reserved: 3 core-hours if every job of the first wave ran to its time limit,\n'
        '            12 if each TIMEOUT below its cap were then retried at the cap\n'
    )

    def plan(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        sides: str | None,
        device: str = 'cpu',
        verbose: bool = False,
        standing: dict[str, int] | None = None,
    ) -> str:
        """What `plan` prints for that example in a repository of its own.
        `standing` gives, by output root, the cores of the example's row in
        both runtime tables there; a root it does not name has no table."""
        repository = tmp_path / 'repository'
        for root, cores in (standing or {}).items():
            (repository / root).mkdir(parents=True, exist_ok=True)
            for table in TABLE_NAME.values():
                (repository / root / table).write_text(f'example\tstatus\tcores\na/b.py\tPASS\t{cores}\n')
        # One example planned by hand, with the host's GPU partition and its nodes scripted
        lists = {tier: (['a/b.py'] if tier == 'seconds' else []) for tier in sweep.TIERS}
        planned = sweep.PlanRow(
            'a/b.py', 'seconds', 2, {'python': 900, 'matlab': 3600}, {'python': 3600, 'matlab': 10800}
        )
        monkeypatch.setattr(sweep, 'PROJDIR', repository)
        monkeypatch.setattr(sweep, 'derive_lists', lambda only, examples, include_infeasible=False: lists)
        monkeypatch.setattr(sweep, 'plan_rows', lambda lists: [planned])
        monkeypatch.setattr(sweep, 'gpu_partition', lambda: TEST_PARTITION)
        monkeypatch.setattr(sweep, 'whole_node_cpus', lambda partition: 48)
        arguments = argparse.Namespace(
            only='seconds',
            examples=None,
            verbose=verbose,
            include_infeasible=False,
            sizes=None,
            device=device,
            gpu_partition=None,
            sides=sides,
        )
        sweep.command_plan(arguments)
        return capsys.readouterr().out

    @pytest.mark.parametrize(
        ('side', 'band', 'cap', 'first', 'with_retries'),
        # Python: 2 x (900 + 600) / 3600 = 0.83 core-hours, and 2 x (3600 + 600) / 3600 = 2.33 more at its cap;
        # MATLAB: 2 x (3600 + 600) / 3600 = 2.33, and 2 x (10800 + 600) / 3600 = 6.33 more
        [('python', 15, 60, '1', '3'), ('matlab', 60, 180, '2', '9')],
        ids=['python', 'matlab'],
    )
    def test_only_that_sides_runs_are_counted_and_priced(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        side: str,
        band: int,
        cap: int,
        first: str,
        with_retries: str,
    ):
        printed = self.plan(tmp_path, monkeypatch, capsys, side)
        lines = printed.splitlines()
        assert lines[0] == '1 examples, 1 side-runs'
        assert line_starting(printed, 'bands') == f'  bands   : {side} {band} min: 1'
        assert line_starting(printed, 'caps') == f'  caps    : {side} {cap} min: 1'
        reserved = lines.index(line_starting(printed, 'reserved'))
        assert lines[reserved].startswith(f'  reserved: {first} core-hours if every job of the first wave')
        assert lines[reserved + 1].strip().startswith(f'{with_retries} if each TIMEOUT below its cap')

    @pytest.mark.parametrize(
        ('side', 'first', 'with_retries'),
        # By the node, 48 CPUs a job. Python: 48 x 1500 / 3600 = 20, and 48 x 4200 / 3600 = 56 more;
        # MATLAB: 48 x 4200 / 3600 = 56, and 48 x 11400 / 3600 = 152 more
        [('python', '20', '76'), ('matlab', '56', '208')],
        ids=['python', 'matlab'],
    )
    def test_a_gpu_plan_charges_that_sides_jobs_their_nodes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        side: str,
        first: str,
        with_retries: str,
    ):
        printed = self.plan(tmp_path, monkeypatch, capsys, side, device='gpu')
        assert f'{first} core-hours for the first wave' in printed
        assert f'{with_retries} with each retry at the cap' in printed

    @pytest.mark.parametrize(
        ('side', 'cap', 'budget'), [('python', 3600, 900), ('matlab', 10800, 3600)], ids=['python', 'matlab']
    )
    def test_the_row_of_a_verbose_plan_shows_that_sides_cap_and_budget_alone(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        side: str,
        cap: int,
        budget: int,
    ):
        # The example's row matches the table of the other side, so that no other line names the example
        printed = self.plan(tmp_path, monkeypatch, capsys, side, verbose=True, standing={'Validation': 2})
        [shown] = [line for line in printed.splitlines() if line.endswith('a/b.py')]
        assert f"{{'{side}': {cap}}}  {{'{side}': {budget}}}" in shown
        assert OTHER_SIDE[side] not in shown

    @pytest.mark.parametrize('sides', [None, 'both'], ids=['not-named', 'both'])
    def test_the_plan_of_both_sides_is_printed_as_it_always_was(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sides: str | None
    ):
        # Whatever the other tables hold: a plan of both sides reads neither for this
        assert self.plan(tmp_path, monkeypatch, capsys, sides, standing={'Validation': 4}) == self.BOTH_SIDES

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    @pytest.mark.parametrize(
        ('device', 'standing', 'named'),
        [
            ('cpu', {'Validation': 2, 'ValidationGPU': 4}, False),
            ('cpu', {'Validation': 4, 'ValidationGPU': 2}, True),
            ('cpu', {'ValidationGPU': 2}, True),
            ('gpu', {'Validation': 4, 'ValidationGPU': 2}, False),
            ('gpu', {'Validation': 2, 'ValidationGPU': 4}, True),
        ],
        ids=['cpu-at-its-cores', 'cpu-at-other-cores', 'cpu-no-row', 'gpu-at-its-cores', 'gpu-at-other-cores'],
    )
    def test_an_example_planned_at_other_cores_than_its_standing_row_is_named(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        side: str,
        device: str,
        standing: dict[str, int],
        named: bool,
    ):
        # A CPU sweep's rows go beside Validation/'s tables, and a GPU sweep's beside its output root's
        printed = self.plan(tmp_path, monkeypatch, capsys, side, device=device, standing=standing)
        naming = [line for line in printed.splitlines() if 'a/b.py' in line]
        assert bool(naming) == named, printed
        if named:
            assert all(OTHER_SIDE[side] in line for line in naming), naming


class TestOneSideIsStarted:
    """`start --sides python`, or `matlab`: the side is the conf's last line;
    nothing under the output root is moved or rewritten; where a sweep of both
    sides would move the captures aside, a single side is refused before
    anything is written or moved unless it keeps them; the example starts at
    the size of the pair; and a resume takes the side from the conf and
    refuses another choice."""

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    @pytest.mark.parametrize(
        'case', ['cpu-into-validation', 'cpu-validation-named', 'gpu-into-validationgpu', 'gpu-into-a-named-root']
    )
    def test_without_keep_captures_it_is_refused_before_anything_is_written_or_moved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        options: dict[str, object] = {'device': case[:3]}
        if case == 'cpu-validation-named':
            options['output_root'] = scripted.repository / 'Validation'
        if case == 'gpu-into-a-named-root':
            options['output_root'] = scripted.home / 'gpu-output'
            (scripted.home / 'gpu-output' / f'{OTHER_SIDE[side]}-data').mkdir(parents=True)
            (scripted.home / 'gpu-output' / f'{OTHER_SIDE[side]}-data' / 'old.txt').write_text('old\n')
        before = files_under(scripted.home)
        with pytest.raises(SystemExit, match='--keep-captures'):
            scripted.start(sides=side, **options)
        assert not scripted.rundir.exists()
        assert files_under(scripted.home) == before
        assert scripted.submissions == 0

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    @pytest.mark.parametrize('device', ['cpu', 'gpu'])
    def test_keeping_the_captures_it_starts_and_nothing_under_the_output_roots_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, device: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        before = files_under(scripted.repository)
        scripted.start(sides=side, device=device, keep_captures=True)
        # The side is the conf's last line, after every line a sweep of both sides has
        assert scripted.conf_text().splitlines()[-1] == f"SIDES='{side}'"
        root = scripted.repository / ('ValidationGPU' if device == 'gpu' else 'Validation')
        assert conf_lines(scripted.rundir)['OUTPUT_ROOT'] == str(root)
        assert files_under(scripted.repository) == before
        assert scripted.relays_queued() == 1

    @pytest.mark.parametrize('case', ['a-cpu-sweep-into-another-root', 'a-side-run'])
    def test_where_start_moves_nothing_aside_it_needs_no_keep_captures(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        another = scripted.home / 'another-root'
        (another / 'matlab-data').mkdir(parents=True)
        (another / 'matlab-data' / 'old.mat').write_text('old\n')
        options: dict[str, object] = {'output_root': another}
        if case == 'a-side-run':
            options.update(device='gpu', tag='again', no_tables=True)
        before = files_under(scripted.home)
        scripted.start(sides='python', **options)
        assert scripted.conf_text().splitlines()[-1] == "SIDES='python'"
        assert {name: data for name, data in files_under(scripted.home).items() if name in before} == before
        assert files_under(another) == {'matlab-data/old.mat': b'old\n'}

    def test_a_force_list_is_refused_with_the_matlab_side_alone(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        force = tmp_path / 'force.txt'
        force.write_text('a/b.py\n')
        with pytest.raises(SystemExit, match='--force-gpu'):
            scripted.start(sides='matlab', device='gpu', keep_captures=True, force_gpu=force)
        assert not scripted.rundir.exists()
        # It names Python sides, so the Python side alone takes it
        scripted.start(sides='python', device='gpu', keep_captures=True, force_gpu=force)
        assert (scripted.rundir / 'force_gpu.txt').read_text() == 'a/b.py\n'

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_the_example_starts_at_the_size_of_the_pair(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
    ):
        # 8 cores is what MATLAB's row needs (TestOneExampleFromTheTablesToTheQueue): the Python side run alone
        # starts there too, so that its time compares with the MATLAB row that stands
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=side, keep_captures=True)
        [planned] = sweep.read_tsv(scripted.rundir / 'plan.tsv')
        assert planned['size'] == '8'
        scripted.relay()
        assert scripted.submitted_tasks() == [(side, 8, HOURS_TIME[side])]

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_sizes_by_hand_set_the_one_sides_cores_and_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        sizes = tmp_path / 'sizes.tsv'
        sizes.write_text('a/b.py\t16\t7200\n')
        scripted.start(sides=side, keep_captures=True, sizes=sizes)
        scripted.relay()
        # Its job asks for the cap itself, 2 h, plus 10 minutes
        assert scripted.submitted_tasks() == [(side, 16, '2:10:00')]

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    @pytest.mark.parametrize('device', ['cpu', 'gpu'])
    @pytest.mark.parametrize(
        ('standing_cores', 'named'), [(8, False), (4, True)], ids=['at-its-cores', 'at-other-cores']
    )
    def test_start_names_an_example_planned_at_other_cores_than_its_standing_row(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        side: str,
        device: str,
        standing_cores: int,
        named: bool,
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch, standing_cores=standing_cores)
        scripted.start(sides=side, device=device, keep_captures=True)
        naming = [line for line in capsys.readouterr().out.splitlines() if 'a/b.py' in line]
        assert bool(naming) == named, naming
        if named:
            assert all(OTHER_SIDE[side] in line and '4' in line for line in naming), naming

    @staticmethod
    def resume(scripted: ScriptedSweep, sides: str | None) -> None:
        """`start` again on the RUNDIR, whose relay chain has stopped, with this --sides or none."""
        scripted.commands.clear()
        scripted.relay_waiting = False
        scripted.start(sides=sides)

    @pytest.mark.parametrize(
        ('recorded', 'named'),
        [('python', None), ('matlab', None), ('python', 'python'), ('matlab', 'matlab'), (None, None), (None, 'both')],
        ids=[
            'python-none-named',
            'matlab-none-named',
            'python-named-again',
            'matlab-named-again',
            'both-none-named',
            'both-named',
        ],
    )
    def test_a_resume_takes_the_sides_from_the_conf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: str | None, named: str | None
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=recorded, keep_captures=True)
        conf = scripted.conf_text()
        self.resume(scripted, named)
        assert scripted.relays_queued() == 1
        assert scripted.conf_text() == conf
        # Its relay runs the side recorded, or both
        scripted.commands.clear()
        scripted.relay()
        sides = ['matlab', 'python'] if recorded is None else [recorded]
        assert sorted(side for side, _, _ in scripted.submitted_tasks()) == sides

    @pytest.mark.parametrize(
        ('recorded', 'named'),
        [('python', 'matlab'), ('matlab', 'python'), ('python', 'both'), ('matlab', 'both'), (None, 'python')]
        + [(None, 'matlab')],
        ids=[
            'python-as-matlab',
            'matlab-as-python',
            'python-as-both',
            'matlab-as-both',
            'both-as-python',
            'both-as-matlab',
        ],
    )
    def test_a_resume_that_names_another_choice_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: str | None, named: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=recorded, keep_captures=True)
        conf = scripted.conf_text()
        with pytest.raises(SystemExit, match=f'--sides {named}'):
            self.resume(scripted, named)
        assert scripted.relays_queued() == 0
        assert scripted.conf_text() == conf


class TestOneSideIsRelayed:
    """The relay and `status` read the side from the conf. Only that side is
    submitted; the example is done when that side has a verdict or is given up;
    its row goes to that side's ledger and only that side's table is rebuilt;
    nothing under the output root changes from `start` to the end; a CAPPED
    side moves up alone and is final at the top; and a sweep with no MATLAB
    side reads no mirror and stages no template."""

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_only_that_side_is_submitted_and_its_verdict_settles_the_example(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], side: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        before = files_under(scripted.repository / 'Validation')
        scripted.start(sides=side, keep_captures=True)
        scripted.relay()
        assert scripted.submitted_tasks() == [(side, 8, HOURS_TIME[side])]
        assert [task['side'] for task in sweep.read_tsv(scripted.rundir / 'tasks.tsv')] == [side]
        assert '0 examples done (0 side(s) given up), 1 side-run(s) queued or running, 0 owed' in scripted.last_status()
        # Its one verdict: the row is written, that side's table alone is rebuilt, and the sweep is complete
        settled = scripted.finish(side, 'PASS')
        scripted.commands.clear()
        capsys.readouterr()
        scripted.relay()
        assert scripted.ledgers() == {HOURS_STAGE[side]: settled + '\n'}
        assert scripted.builders_run() == [BUILDER[side]]
        assert '1 examples done (0 side(s) given up), 0 side-run(s) queued or running, 0 owed' in scripted.last_status()
        assert 'nothing owed and nothing running: the sweep is complete' in capsys.readouterr().out
        assert scripted.submitted_tasks() == []
        # No stage of the other side, and nothing under the output root moved, rewritten or added
        assert not list(scripted.rundir.glob(f'*-{OTHER_SIDE[side]}-*'))
        scripted.status()
        assert files_under(scripted.repository / 'Validation') == before

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_a_side_given_up_settles_the_example_with_no_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=side, keep_captures=True)
        scripted.relay()
        # The harness fails it twice: it is retried once, then given up, and nothing is owed
        scripted.finish(side, 'HARNESS')
        scripted.relay()
        scripted.finish(side, 'HARNESS')
        scripted.relay()
        assert '1 examples done (1 side(s) given up), 0 side-run(s) queued or running, 0 owed' in scripted.last_status()
        assert scripted.ledgers() == {}
        assert [submitted for submitted, _, _ in scripted.submitted_tasks()] == [side, side]

    def test_the_relay_reads_the_side_from_the_conf_alone(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # A sweep of both sides whose conf is given the line runs that side alone ...
        scripted = ScriptedSweep(tmp_path, monkeypatch, name='given-the-line')
        scripted.start(keep_captures=True)
        with (scripted.rundir / 'oneoff.conf').open('a') as handle:
            handle.write("SIDES='matlab'\n")
        scripted.relay()
        assert [side for side, _, _ in scripted.submitted_tasks()] == ['matlab']
        # ... and a sweep of one side whose conf loses the line runs both, as every conf without it does
        scripted = ScriptedSweep(tmp_path, monkeypatch, name='without-the-line')
        scripted.start(sides='python', keep_captures=True)
        conf = scripted.rundir / 'oneoff.conf'
        conf.write_text(''.join(line for line in conf.read_text().splitlines(keepends=True) if 'SIDES' not in line))
        scripted.relay()
        assert sorted(side for side, _, _ in scripted.submitted_tasks()) == ['matlab', 'python']

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_a_capped_side_moves_up_alone_a_rung_at_a_time_and_is_final_at_the_top(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], side: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=side, keep_captures=True)
        scripted.relay()
        for above in (16, 32, 48):
            scripted.finish(side, 'CAPPED')
            scripted.commands.clear()
            capsys.readouterr()
            scripted.relay()
            # That side alone, a rung up, at its own cap; and the relay says where the example now stands
            assert scripted.submitted_tasks() == [(side, above, HOURS_TIME[side])]
            assert scripted.ledgers() == {}
            moved = [line for line in capsys.readouterr().out.splitlines() if 'a/b.py' in line]
            assert moved and all(re.search(r'\b8\b', line) and re.search(rf'\b{above}\b', line) for line in moved), (
                moved
            )
        # CAPPED at the top is its verdict
        settled = scripted.finish(side, 'CAPPED')
        scripted.commands.clear()
        scripted.relay()
        assert scripted.submitted_tasks() == []
        assert scripted.ledgers() == {HOURS_STAGE[side]: settled + '\n'}
        assert settled.split('|')[11] == '48'
        assert {task['side'] for task in sweep.read_tsv(scripted.rundir / 'tasks.tsv')} == {side}
        # `status` names the example that moved, and the cores it was planned at and ended on
        capsys.readouterr()
        scripted.status()
        moved = [line for line in capsys.readouterr().out.splitlines() if 'a/b.py' in line]
        assert moved and all(re.search(r'\b8\b', line) and re.search(r'\b48\b', line) for line in moved), moved

    def test_a_sweep_of_the_python_side_reads_no_mirror_and_stages_no_template(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides='python', keep_captures=True)
        scripted.commands.clear()
        # A file another session's MATLAB run left in the mirror is none of this sweep's
        scripted.mirror_status = '?? kernel/cache/sle_operators_rank_2.mat\n'
        scripted.relay()
        assert not (scripted.rundir / 'HALTED.txt').exists()
        assert scripted.mirror_commands() == []
        assert scripted.stagings() == []
        assert scripted.submitted_tasks() == [('python', 8, HOURS_TIME['python'])]

    @pytest.mark.parametrize('sides', ['matlab', None], ids=['matlab', 'both'])
    def test_a_sweep_with_a_matlab_side_stages_the_template_and_halts_on_a_mirror_that_is_not_clean(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sides: str | None
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch, name='clean')
        scripted.start(sides=sides, keep_captures=True)
        scripted.relay()
        assert len(scripted.stagings()) == 1
        assert 'matlab' in [side for side, _, _ in scripted.submitted_tasks()]
        scripted = ScriptedSweep(tmp_path, monkeypatch, name='not-clean')
        scripted.start(sides=sides, keep_captures=True)
        scripted.mirror_status = '?? kernel/cache/sle_operators_rank_2.mat\n'
        scripted.relay()
        assert 'Spinach-main-live is not clean' in (scripted.rundir / 'HALTED.txt').read_text()
        assert scripted.stagings() == [] and scripted.submitted_tasks() == []

    @pytest.mark.parametrize('sides', ['python', 'matlab', None], ids=['python', 'matlab', 'both'])
    def test_a_change_under_src_halts_a_sweep_of_any_sides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sides: str | None
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=sides, keep_captures=True)
        scripted.src_status = ' M src/spintropy/kernel/create.py\n'
        scripted.relay()
        assert 'src/ differs from' in (scripted.rundir / 'HALTED.txt').read_text()
        assert scripted.submitted_tasks() == []

    def test_a_conf_whose_sides_names_no_side_submits_nothing_and_halts_after_three_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(keep_captures=True)
        with (scripted.rundir / 'oneoff.conf').open('a') as handle:
            handle.write("SIDES='pyhton'\n")
        scripted.commands.clear()
        for count in (1, 2):
            scripted.relay()
            # Neither side: the run is counted as failed, and its successor is queued all the same
            assert (scripted.rundir / 'relay_failures.txt').read_text() == f'{count}\n'
            assert not (scripted.rundir / 'HALTED.txt').exists()
            assert scripted.relays_queued() == count
        scripted.relay()
        assert 'pyhton' in (scripted.rundir / 'HALTED.txt').read_text()
        assert scripted.submitted_tasks() == []

    @pytest.mark.parametrize('side', ['python', 'matlab'])
    def test_status_names_the_one_side_the_sweep_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], side: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=side, keep_captures=True)
        capsys.readouterr()
        scripted.status()
        printed = capsys.readouterr().out.splitlines()
        # What a sweep of both sides prints at this point names no side (TestASweepOfBothSidesIsWhatItWas)
        assert [line for line in printed if side in line], printed
        assert printed[0] == 'attempts: none yet'
        assert printed[-2:] == ['queue: 0 task(s), 0 CPU(s)', 'relay: none queued']


def drive_a_sweep_of_both_sides(scripted: ScriptedSweep, sides: str | None) -> None:
    """A whole sweep of both sides, started with this --sides (none, or
    `both`) into Validation/ without --keep-captures: `start`, a relay run
    that submits, Python's PASS and a relay run, MATLAB's PASS and a relay run
    that settles the example and ends, then `status`."""
    scripted.start(sides=sides)
    scripted.relay()
    scripted.finish('python', 'PASS')
    scripted.relay()
    scripted.finish('matlab', 'PASS')
    scripted.relay()
    scripted.status()


def as_one_text(text: str, home: Path) -> str:
    """A text of a scripted sweep with its home and every stamp of the clock
    replaced, so that two sweeps in two homes compare."""
    return re.sub(r'\d{8}T\d{6}', 'STAMP', text.replace(str(home), 'HOME'))


class TestASweepOfBothSidesIsWhatItWas:
    """`--sides both`, and no --sides, is the sweep of both sides, and its
    conf has no line for the sides. Every expectation is typed here from the
    script as it was before the option: what `start` writes and moves, what
    the relay submits, stages and builds, when the example is done, and what
    `status` prints."""

    @pytest.mark.parametrize('sides', [None, 'both'], ids=['not-named', 'both'])
    @pytest.mark.parametrize('device', ['cpu', 'gpu'])
    def test_the_conf_has_no_line_for_the_sides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sides: str | None, device: str
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        scripted.start(sides=sides, device=device)
        keys = CONF_KEYS + (['DEVICE', 'GPU_PARTITION'] if device == 'gpu' else [])
        assert list(conf_lines(scripted.rundir)) == keys
        assert 'SIDES' not in scripted.conf_text()

    @pytest.mark.parametrize('sides', [None, 'both'], ids=['not-named', 'both'])
    def test_both_sides_run_from_start_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sides: str | None
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        validation = scripted.repository / 'Validation'
        tables = {table: (validation / table).read_bytes() for table in TABLE_NAME.values()}
        # `start` moves every folder of both sides aside, and leaves the tables
        scripted.start(sides=sides)
        folders = sorted(path.name for path in validation.iterdir() if path.is_dir())
        assert [name.split('.superseded-')[0] for name in folders] == sorted(OUTPUT_FOLDERS)
        assert all('.superseded-' in name for name in folders)
        assert {table: (validation / table).read_bytes() for table in TABLE_NAME.values()} == tables
        # The relay reads the mirror, stages the template and submits both sides, each at its own time
        scripted.relay()
        assert ['git', '--no-optional-locks', '-C', 'Spinach-main-live', 'status', '--porcelain'] in scripted.commands
        assert len(scripted.stagings()) == 1
        assert sorted(scripted.submitted_tasks()) == [('matlab', 8, '24:10:00'), ('python', 8, '12:10:00')]
        # One side's verdict settles nothing
        python_row = scripted.finish('python', 'PASS')
        scripted.relay()
        assert scripted.ledgers() == {}
        assert '0 examples done (0 side(s) given up), 1 side-run(s) queued or running, 0 owed' in scripted.last_status()
        # Both do: a row in each ledger, and both tables rebuilt
        matlab_row = scripted.finish('matlab', 'PASS')
        scripted.commands.clear()
        scripted.relay()
        assert scripted.ledgers() == {'5-matlab-hours': matlab_row + '\n', '6-python-hours': python_row + '\n'}
        assert sorted(scripted.builders_run()) == sorted(BUILDER.values())
        capsys.readouterr()
        scripted.status()
        assert capsys.readouterr().out.splitlines() == [
            f'last relay: {SCRIPTED_NOW}: 1 examples done (0 side(s) given up), '
            '0 side-run(s) queued or running, 0 owed',
            'attempts: matlab PASS 1, python PASS 1',
            '  5-matlab-hours: PASS 1',
            '  6-python-hours: PASS 1',
            'queue: 0 task(s), 0 CPU(s)',
            'relay: none queued',
        ]

    def test_naming_both_prints_runs_and_writes_what_naming_nothing_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        seen = {}
        for name, sides in (('not-named', None), ('both', 'both')):
            scripted = ScriptedSweep(tmp_path, monkeypatch, name=name)
            capsys.readouterr()
            drive_a_sweep_of_both_sides(scripted, sides)
            seen[name] = (
                as_one_text(capsys.readouterr().out, scripted.home),
                [[as_one_text(word, scripted.home) for word in words] for words in scripted.commands],
                {
                    as_one_text(path, scripted.home): as_one_text(data.decode(), scripted.home)
                    for path, data in files_under(scripted.home).items()
                },
            )
        assert seen['both'] == seen['not-named']
        # The sweep that was compared ran to its end
        assert 'the sweep is complete' in seen['both'][0]


class TestTheSidesOptionOnTheCommandLine:
    """`plan` and `start` take --sides python, matlab or both, and `status`
    does not; a `start` that names none resumes a RUNDIR of one side."""

    @staticmethod
    def main(monkeypatch: pytest.MonkeyPatch, *words: object) -> None:
        """The script's main, given this command line."""
        monkeypatch.setattr(sys, 'argv', ['oneoff_sweep.py', *(str(word) for word in words)])
        sweep.main()

    @pytest.mark.parametrize(
        ('named', 'side_runs'),
        [(['--sides', 'python'], 1), (['--sides', 'matlab'], 1), (['--sides', 'both'], 2), ([], 2)],
        ids=['python', 'matlab', 'both', 'not-named'],
    )
    def test_plan_takes_the_option(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        named: list[str],
        side_runs: int,
    ):
        ScriptedSweep(tmp_path, monkeypatch)
        self.main(monkeypatch, 'plan', '--only', 'hours', *named)
        assert capsys.readouterr().out.splitlines()[0] == f'1 examples, {side_runs} side-runs'

    def test_start_takes_it_and_a_start_that_names_none_resumes_the_rundir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        self.main(monkeypatch, 'start', scripted.rundir, '--only', 'hours', '--keep-captures', '--sides', 'python')
        assert scripted.conf_text().splitlines()[-1] == "SIDES='python'"
        # The chain stops, and a plain `start RUNDIR` queues its relay again
        scripted.commands.clear()
        scripted.relay_waiting = False
        self.main(monkeypatch, 'start', scripted.rundir)
        assert scripted.relays_queued() == 1
        scripted.relay()
        assert [side for side, _, _ in scripted.submitted_tasks()] == ['python']

    def test_a_start_that_names_none_is_a_sweep_of_both_sides(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        self.main(monkeypatch, 'start', scripted.rundir, '--only', 'hours')
        assert list(conf_lines(scripted.rundir)) == CONF_KEYS
        scripted.relay()
        assert sorted(side for side, _, _ in scripted.submitted_tasks()) == ['matlab', 'python']

    @pytest.mark.parametrize(
        'words',
        [
            ('plan', '--sides', 'octave'),
            ('start', 'RUNDIR', '--sides', 'python,matlab'),
            ('status', 'RUNDIR', '--sides'),
        ]
        + [('status', 'RUNDIR', '--sides', 'python'), ('stop', 'RUNDIR', '--sides', 'python')],
        ids=['no-such-side', 'two-sides-in-one-word', 'no-word', 'status', 'stop'],
    )
    def test_any_other_word_and_any_other_command_refuse_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: tuple[str, ...]
    ):
        scripted = ScriptedSweep(tmp_path, monkeypatch)
        with pytest.raises(SystemExit) as stopped:
            self.main(monkeypatch, *(str(scripted.rundir) if word == 'RUNDIR' else word for word in words))
        # The command line itself is refused, before any command runs
        assert stopped.value.code == 2
        assert scripted.commands == [] and not scripted.rundir.exists()


class TestOneSideAgainstTheRealBuilder:
    """The Python side of one example measured again by a GPU sweep that keeps
    the captures, with the repository's own builder run on the sweep's own
    tables: the example's row in the Python table is the new run's, every other
    row of that table is what it was, and the MATLAB table and every capture,
    figure and text under the output root are byte for byte what they were.
    The two examples are the roster's own, since the builder writes a row for
    each roster example."""

    @staticmethod
    def rows(table: Path) -> dict[str, dict[str, str]]:
        """A runtime table's rows, by example."""
        return {entry['example']: entry for entry in sweep.read_tsv(table)}

    def test_only_that_examples_row_of_that_sides_table_changes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        roster = [
            line.split('\t')[0] for line in (ROOT / 'Validation' / 'corpus' / 'roster.txt').read_text().splitlines()
        ]
        measured_again, standing = [example for example in roster if not example.startswith('benchmarks/')][:2]
        scripted = ScriptedSweep(tmp_path, monkeypatch, example=measured_again)
        scripted.real_builders = True
        root = scripted.repository / 'ValidationGPU'
        # The Python table as an earlier sweep's builder left it: both examples measured, on 8 cores
        earlier = tmp_path / 'earlier-results.txt'
        earlier.write_text(
            ''.join(
                f'PASS|{example}|0|500.0|43200|2000.0|490.0|1|cgroup|oneoff|3000.0|8|gpu\n'
                for example in (measured_again, standing)
            )
        )
        (root / TABLE_NAME['python']).unlink()
        built = subprocess.run(
            [sys.executable, BUILDER['python'], 'build', str(earlier)],
            cwd=ROOT,
            env={**os.environ, 'SPINTROPY_RUNTIME_TABLE': str(root / TABLE_NAME['python'])},
            text=True,
            capture_output=True,
            timeout=300,
        )
        assert built.returncode == 0, built.stderr
        rows_before = self.rows(root / TABLE_NAME['python'])
        assert rows_before[measured_again]['measured_s'] == rows_before[standing]['measured_s'] == '500.0'
        others_before = {
            name: data
            for name, data in files_under(scripted.repository).items()
            if not name.endswith(TABLE_NAME['python'])
        }

        scripted.start(sides='python', device='gpu', keep_captures=True)
        scripted.relay()
        scripted.finish('python', 'PASS')
        scripted.commands.clear()
        scripted.relay()

        # The one build, of the Python table, which holds the new run of the one example
        assert scripted.builders_run() == [BUILDER['python']]
        rows_after = self.rows(root / TABLE_NAME['python'])
        assert (rows_after[measured_again]['status'], rows_after[measured_again]['measured_s']) == ('PASS', '77.7')
        assert rows_after[measured_again]['cores'] == '8'
        del rows_before[measured_again], rows_after[measured_again]
        assert rows_after == rows_before
        # The MATLAB table, both sides' folders and Validation/ are what they were
        others_after = {
            name: data
            for name, data in files_under(scripted.repository).items()
            if not name.endswith(TABLE_NAME['python'])
        }
        assert others_after == others_before
