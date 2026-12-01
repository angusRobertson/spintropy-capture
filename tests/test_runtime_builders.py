"""The runtime-table builders: which rows get a tier, what a rebuild keeps and clears, what it refuses, how it writes.

Not a port test: `scripts/example_runtimes.py` and `scripts/matlab_runtimes.py`
have no MATLAB counterpart. They merge corpus ledgers into
`Validation/spintropy_runtimes.tsv` and `Validation/matlab_runtimes.tsv`, which
selection (`guards_select_tier`), the one-off sweep's sizing and the parity
comparison all read. Every test here builds a table from fixture ledgers in a
directory of its own under tmp/, never from the real ledgers and never into
Validation/, and each fails if its rule is dropped:

  (1) a FAIL or a CAPPED row gets no measured tier, so selection reads its
      declared tier;
  (2) a release older than R2026a without '+shim' is refused, since such a
      MATLAB runs Spinach only through the release shim;
  (3) a rebuild keeps a row's `measured_on` when it brings the run the table
      already holds, and dates a new run by the build that brings it;
  (4) a re-measured row's `compute_s` is the new run's, or none: a TIMEOUT
      prints none;
  (5) the table is replaced whole or not at all;
  (6) the sweep's own rows, merged as its relay merged them, come out as
      (1) to (4) say, where the tables the old builders left read otherwise;
  (7) the floor of (2) is the one upstream's own release check sets, and a
      build killed while it writes leaves the old table.

The tests of (6) and (7) do not rest on the builders' reading of the rules.
(6) replays real rows: each Python and MATLAB table row as committed on
2026-10-09, before the sweep, and each stage ledger row verbatim, appended on
the day the sweep's record of attempts says it was resolved, with the whole
stage ledger rebuilt each time, as `oneoff_sweep.write_rows` does. (7)
reads the floor from Spinach-main-live's existentials.m, and kills the build
with SIGKILL in an interpreter of its own.

WHAT THE FIXTURE ROWS ARE. The sweep's own, read from its stage ledgers on
2026-10-29: `extremes/fluoroisooctane.py`'s
Python FAIL (92.5 s of wall, 75.836 s of CPU on 4 cores), and two rows the
builders had left with an earlier run's body time beside a TIMEOUT's clocks.
Python `esr_liq_pulsed/relaxation_parafluorotoluene.py` timed out on 48 cores
and its table row kept 1732.606, the body time of its PASS of 2026-07-30;
MATLAB `esr_sol_pulsed/eseem_nitroxide_powder.py` timed out on 1 core and kept
123.203, that of its PASS of 2026-10-09. Neither TIMEOUT's ledger row has a
body time, and neither kept log has a COMPUTE_S line. The examples are renamed
to fit the fixture roster.
"""

from __future__ import annotations

import dataclasses
import datetime
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import types
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import pytest

from _paths import MATLAB, ROOT

sys.path.insert(0, str(ROOT / 'scripts'))

import example_runtimes  # noqa: E402
import matlab_runtimes  # noqa: E402

#: Each side's builder, and the table it writes
BUILDERS = {'python': example_runtimes, 'matlab': matlab_runtimes}
TABLE_NAMES = {'python': 'spintropy_runtimes.tsv', 'matlab': 'matlab_runtimes.tsv'}

#: Field 13 of a ledger row: the device a Python run reported, the release a MATLAB run reported
FIELD_13 = {'python': 'cpu', 'matlab': 'R2025b+shim'}

#: The fixture roster and its declared tiers
DECLARED = {
    'x/fail.py': 'hours',
    'x/pass.py': 'hours',
    'x/capped.py': 'minutes',
    'x/timeout.py': 'seconds',
    'x/unmeasured.py': 'hours',
}

#: The days of a first build and of a later rebuild
FIRST_DAY = '2026-10-15'
LATER_DAY = '2026-10-29'


def ledger_row(
    side: str,
    status: str,
    example: str,
    wall_s: float,
    compute_s: float | None,
    cpu_s: float | None,
    cores: int,
    field_13: str | None = None,
    peak_mb: float = 512.0,
) -> str:
    """One ledger row as `oneoff.sbatch` writes it, all thirteen fields."""
    exit_code = {'PASS': 0, 'TIMEOUT': 124, 'CAPPED': 137}.get(status, 1)
    fields = [
        status,
        example,
        exit_code,
        f'{wall_s:.1f}',
        3600,
        f'{peak_mb:.1f}',
        '-' if compute_s is None else f'{compute_s:.3f}',
        3,
        'cgroup',
        'oneoff',
        '-' if cpu_s is None else f'{cpu_s:.3f}',
        cores,
        FIELD_13[side] if field_13 is None else field_13,
    ]
    return '|'.join(str(field) for field in fields)


def fail_row(side: str) -> str:
    """fluoroisooctane's Python FAIL, as the sweep measured it."""
    return ledger_row(side, 'FAIL', 'x/fail.py', 92.5, 85.702, 75.836, 4)


def pass_row(side: str, wall_s: float = 40.3, cpu_s: float = 21.130) -> str:
    """A PASS in seconds on one core."""
    return ledger_row(side, 'PASS', 'x/pass.py', wall_s, 30.592, cpu_s, 1)


@dataclasses.dataclass
class Bench:
    """A corpus of its own under tmp/, and one side's builder pointed at it."""

    side: str
    module: types.ModuleType
    root: Path
    monkeypatch: pytest.MonkeyPatch
    written: int = 0

    @property
    def table(self) -> Path:
        """The table the builder writes."""
        return Path(self.module.TABLE)

    def ledger(self, *rows: str) -> Path:
        """A new ledger holding these rows."""
        self.written += 1
        path = self.root / f'ledger_{self.written}.txt'
        path.write_text(''.join(row + '\n' for row in rows), encoding='utf-8')
        return path

    def build(self, *ledgers: Path, today: str, workers: str = '1') -> None:
        """Merge these ledgers into the table as the builder would on the given day."""
        day = datetime.date.fromisoformat(today)
        clock = types.SimpleNamespace(date=types.SimpleNamespace(today=lambda: day))
        self.monkeypatch.setattr(self.module, 'datetime', clock)
        self.module.build(list(ledgers), workers)

    def rows(self) -> dict[str, dict[str, str]]:
        """The table as written, by example, read by its own header."""
        header, *body = self.table.read_text(encoding='utf-8').splitlines()
        columns = header.split('\t')
        return {fields[0]: dict(zip(columns, fields)) for fields in (line.split('\t') for line in body)}

    def store(self, row: dict[str, str]) -> None:
        """Write a table holding this one row, as an earlier build would have left it."""
        cells = [row.get(column, '-') for column in self.module.HEADER]
        self.table.write_text('\t'.join(self.module.HEADER) + '\n' + '\t'.join(cells) + '\n', encoding='utf-8')


def make_bench(side: str, monkeypatch: pytest.MonkeyPatch, declared: Mapping[str, str] = DECLARED) -> Iterator[Bench]:
    """A roster, a tier map and an empty examples tree under a fresh tmp/ directory, and the builder's paths at them."""
    root = Path(tempfile.mkdtemp(prefix='runtime-builders-', dir=ROOT / 'tmp'))
    corpus = root / 'Validation' / 'corpus'
    corpus.mkdir(parents=True)
    (corpus / 'roster.txt').write_text(''.join(f'{example}\t{example}\n' for example in declared), encoding='utf-8')
    (corpus / 'tiers.txt').write_text(
        ''.join(f'{example}|{tier}\n' for example, tier in declared.items()), encoding='utf-8'
    )
    (root / 'examples').mkdir()
    module = BUILDERS[side]
    monkeypatch.setattr(module, 'ROSTER', corpus / 'roster.txt')
    monkeypatch.setattr(module, 'TIER_MAP', corpus / 'tiers.txt')
    monkeypatch.setattr(module, 'EXAMPLES', root / 'examples')
    monkeypatch.setattr(module, 'TABLE', root / 'Validation' / TABLE_NAMES[side])
    # The Python builder's memory-probe fallback, pointed at a file that does not exist
    if side == 'python':
        monkeypatch.setattr(module, 'MEM_PROBE', root / 'memory_probe.tsv')
    yield Bench(side, module, root, monkeypatch)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(params=['python', 'matlab'])
def bench(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """Either side's builder."""
    yield from make_bench(request.param, monkeypatch)


@pytest.fixture
def python_bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """The Python builder, whose table selection reads."""
    yield from make_bench('python', monkeypatch)


@pytest.fixture
def matlab_bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """The MATLAB builder, which records the release."""
    yield from make_bench('matlab', monkeypatch)


def selected(root: Path, tier: str) -> list[str]:
    """What `guards_select_tier` selects for one tier from the Python table under root."""
    out = root / f'selected_{tier}.txt'
    snippet = (
        f'. scripts/lib/runner_guards.sh >/dev/null && GUARDS_ROOT={shlex.quote(str(root))} && '
        f'guards_select_tier {tier} {shlex.quote(str(out))}'
    )
    result = subprocess.run(['bash', '-c', snippet], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f'guards_select_tier {tier} exited {result.returncode}:\n{result.stderr}'
    return out.read_text(encoding='utf-8').split()


# ----------------------------------------------------------------------------
# (1) a FAIL or a CAPPED row gets no measured tier
# ----------------------------------------------------------------------------


def test_a_fail_or_a_capped_row_gets_no_measured_tier(bench: Bench) -> None:
    bench.build(
        bench.ledger(
            fail_row(bench.side),
            ledger_row(bench.side, 'CAPPED', 'x/capped.py', 640.2, None, 600.0, 2),
            pass_row(bench.side),
            ledger_row(bench.side, 'TIMEOUT', 'x/timeout.py', 3600.4, None, 3598.2, 1),
        ),
        today=FIRST_DAY,
    )

    # A PASS is tiered, a TIMEOUT bounded, and the other two left as an example never measured
    tiers = {example: (row['measured_tier'], row['tier_basis']) for example, row in bench.rows().items()}
    assert tiers == {
        'x/fail.py': ('-', '-'),
        'x/pass.py': ('seconds', 'cpu'),
        'x/capped.py': ('-', '-'),
        'x/timeout.py': ('>=minutes', 'bounded'),
        'x/unmeasured.py': ('-', '-'),
    }


def test_selection_reads_the_declared_tier_of_an_example_that_failed(python_bench: Bench) -> None:
    """`guards_select_tier`, unchanged, takes a row with no measured tier at its declared one.

    fluoroisooctane is declared `hours` and failed in 92.5 s. Tiered on that
    time, it would be selected into the seconds stage, where its MATLAB side
    would have a one-hour cap. Every legacy runner selects through the same
    function.
    """
    python_bench.build(python_bench.ledger(fail_row('python'), pass_row('python')), today=FIRST_DAY)

    seconds, hours = selected(python_bench.root, 'seconds'), selected(python_bench.root, 'hours')

    assert 'x/fail.py' in hours
    assert 'x/fail.py' not in seconds
    # A PASS is still selected by its measurement, against its declared hours
    assert 'x/pass.py' in seconds
    assert 'x/pass.py' not in hours


# ----------------------------------------------------------------------------
# (2) a bare release older than R2026a is refused
# ----------------------------------------------------------------------------


@pytest.mark.parametrize('release', ['R2025b', 'R2022a'])
def test_a_release_older_than_r2026a_without_the_shim_mark_is_refused(matlab_bench: Bench, release: str) -> None:
    ledger = matlab_bench.ledger(ledger_row('matlab', 'PASS', 'x/pass.py', 40.3, 30.592, 21.130, 1, release))

    with pytest.raises(SystemExit, match='older than R2026a'):
        matlab_runtimes.read_ledger(ledger)

    # And the build stops before it writes anything
    with pytest.raises(SystemExit, match='older than R2026a'):
        matlab_bench.build(ledger, today=FIRST_DAY)
    assert not matlab_bench.table.exists()


@pytest.mark.parametrize('release', ['R2025b+shim', 'R2022a+shim', 'R2026a', 'R2026b'])
def test_a_release_that_can_have_run_spinach_is_recorded_as_given(matlab_bench: Bench, release: str) -> None:
    matlab_bench.build(
        matlab_bench.ledger(ledger_row('matlab', 'PASS', 'x/pass.py', 40.3, 30.592, 21.130, 1, release)),
        today=FIRST_DAY,
    )

    assert matlab_bench.rows()['x/pass.py']['matlab_release'] == release


@pytest.mark.parametrize('release', ['R2025b Update 5', 'R2025', 'r2026a'])
def test_a_release_of_another_shape_is_still_refused(matlab_bench: Bench, release: str) -> None:
    ledger = matlab_bench.ledger(ledger_row('matlab', 'PASS', 'x/pass.py', 40.3, 30.592, 21.130, 1, release))

    with pytest.raises(SystemExit, match=r'not R<yyyy><a\|b>\[\+shim\]'):
        matlab_runtimes.read_ledger(ledger)


# ----------------------------------------------------------------------------
# (3) a row is dated by its run, not by the build
# ----------------------------------------------------------------------------


def test_rebuilding_an_unchanged_ledger_changes_nothing(bench: Bench) -> None:
    """The one-off sweep rebuilds a stage's whole ledger each time one of its examples settles."""
    ledger = bench.ledger(
        fail_row(bench.side),
        ledger_row(bench.side, 'CAPPED', 'x/capped.py', 640.2, None, 600.0, 2),
        pass_row(bench.side),
        ledger_row(bench.side, 'TIMEOUT', 'x/timeout.py', 3600.4, None, 3598.2, 1),
    )
    bench.build(ledger, today=FIRST_DAY)
    first = bench.table.read_bytes()

    bench.build(ledger, today=LATER_DAY)

    dates = {example: row['measured_on'] for example, row in bench.rows().items()}
    assert dates == {
        'x/fail.py': FIRST_DAY,
        'x/pass.py': FIRST_DAY,
        'x/capped.py': FIRST_DAY,
        'x/timeout.py': FIRST_DAY,
        'x/unmeasured.py': '-',
    }
    assert bench.table.read_bytes() == first


def test_a_new_run_is_dated_by_the_build_that_brings_it(bench: Bench) -> None:
    bench.build(bench.ledger(fail_row(bench.side), pass_row(bench.side)), today=FIRST_DAY)

    # Run again: a new wall and a new CPU time
    bench.build(bench.ledger(pass_row(bench.side, wall_s=41.0, cpu_s=21.902)), today=LATER_DAY)

    rows = bench.rows()
    assert (rows['x/pass.py']['measured_s'], rows['x/pass.py']['measured_on']) == ('41.0', LATER_DAY)
    # An example the second ledger did not hold keeps its date
    assert rows['x/fail.py']['measured_on'] == FIRST_DAY


@dataclasses.dataclass(frozen=True)
class StaleRow:
    """A TIMEOUT's row as the table held it, beside an earlier run's body time."""

    wall_s: float
    cpu_s: float
    cores: int
    peak_mb: float
    stale_compute_s: str
    measured_on: str
    release: str


#: relaxation_parafluorotoluene's Python row and eseem_nitroxide_powder's MATLAB
#: row, with the bare release a lost '+shim' leaves
STALE = {
    'python': StaleRow(43201.9, 43310.866, 48, 179260.6, '1732.606', '2026-10-18', '-'),
    'matlab': StaleRow(3600.4, 4.914, 1, 128.8, '123.203', '2026-10-15', 'R2025b'),
}


def test_a_row_corrected_without_a_new_run_keeps_its_date(bench: Bench) -> None:
    """A repair: the same TIMEOUT, its body time cleared, and a MATLAB row's '+shim' restored.

    Neither is a new run, so neither may re-date the row: `measured_on` is
    what tells a COSMOS row from an earlier workstation's, and the sweep's
    time margin reads it.
    """
    # The table holds the TIMEOUT beside an earlier run's body time
    stale = STALE[bench.side]
    bench.store(
        {
            'example': 'x/timeout.py',
            'declared_tier': 'seconds',
            'status': 'TIMEOUT',
            'measured_s': f'{stale.wall_s:.1f}',
            'compute_s': stale.stale_compute_s,
            'cpu_s': f'{stale.cpu_s:.3f}',
            'measured_tier': '>=seconds',
            'tier_basis': 'bounded',
            'peak_rss_mb': f'{stale.peak_mb:.1f}',
            'peak_source': 'cgroup-lower-bound(timeout)',
            'gpu_declared': 'no',
            'gpu_used': 'no',
            'workers': '-',
            'cores': str(stale.cores),
            'mode': 'oneoff',
            'measured_on': stale.measured_on,
            'matlab_release': stale.release,
        }
    )

    # The same run, from a ledger, merged on a later day
    timeout = ledger_row(
        bench.side, 'TIMEOUT', 'x/timeout.py', stale.wall_s, None, stale.cpu_s, stale.cores, peak_mb=stale.peak_mb
    )

    bench.build(bench.ledger(timeout), today=LATER_DAY, workers='-')

    row = bench.rows()['x/timeout.py']
    assert (row['compute_s'], row['measured_on']) == ('-', stale.measured_on)
    if bench.side == 'matlab':
        assert row['matlab_release'] == 'R2025b+shim'


# ----------------------------------------------------------------------------
# (4) compute_s is reset with the run
# ----------------------------------------------------------------------------

#: A PASS of x/timeout.py, then a TIMEOUT of it, which prints no body time
EARLIER_PASS = ('PASS', 'x/timeout.py', 40.3, 30.592, 21.130, 1)
LATER_TIMEOUT = ('TIMEOUT', 'x/timeout.py', 3600.4, None, 3598.2, 1)


def test_a_timeout_re_measurement_clears_an_earlier_compute_s(bench: Bench) -> None:
    bench.build(bench.ledger(ledger_row(bench.side, *EARLIER_PASS)), today=FIRST_DAY)

    bench.build(bench.ledger(ledger_row(bench.side, *LATER_TIMEOUT)), today=LATER_DAY)

    row = bench.rows()['x/timeout.py']
    assert (row['status'], row['measured_s'], row['compute_s'], row['measured_on']) == (
        'TIMEOUT',
        '3600.4',
        '-',
        LATER_DAY,
    )


def test_a_later_ledger_of_one_build_brings_its_own_body_time_or_none(bench: Bench) -> None:
    earlier = bench.ledger(ledger_row(bench.side, *EARLIER_PASS))
    later = bench.ledger(ledger_row(bench.side, *LATER_TIMEOUT))

    bench.build(earlier, later, today=LATER_DAY)

    row = bench.rows()['x/timeout.py']
    assert (row['status'], row['measured_s'], row['compute_s']) == ('TIMEOUT', '3600.4', '-')


def test_a_later_row_with_no_wall_time_keeps_the_earlier_body_time_with_its_wall(bench: Bench) -> None:
    """A row of three fields, as the oldest ledgers wrote, carries no run: the wall and body times stay together."""
    earlier = bench.ledger(ledger_row(bench.side, *EARLIER_PASS))
    status_only = bench.ledger('FAIL|x/timeout.py|1')

    bench.build(earlier, status_only, today=LATER_DAY)

    row = bench.rows()['x/timeout.py']
    assert (row['status'], row['measured_s'], row['compute_s']) == ('FAIL', '40.3', '30.592')


# ----------------------------------------------------------------------------
# (5) the table is replaced whole or not at all
# ----------------------------------------------------------------------------


def test_a_write_that_fails_part_way_leaves_the_old_table(bench: Bench) -> None:
    """A write that stops after it has begun leaves the table as it was, and no file beside it.

    The write is stopped here by text no write can encode: a WORKERS that is
    not UTF-8, which os.environ hands over as a lone surrogate. A table
    written in place is opened, and so truncated, before the text is
    encoded, as it is before a relay killed during its write is stopped.
    """
    bench.build(bench.ledger(pass_row(bench.side)), today=FIRST_DAY)
    before = bench.table.read_bytes()
    beside = sorted(path.name for path in bench.table.parent.iterdir())

    with pytest.raises(UnicodeEncodeError):
        bench.build(bench.ledger(pass_row(bench.side, wall_s=41.0, cpu_s=21.902)), today=LATER_DAY, workers='\udcff')

    assert bench.table.read_bytes() == before
    assert sorted(path.name for path in bench.table.parent.iterdir()) == beside


def test_the_table_is_renamed_into_place_from_its_own_directory(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    """One rename, within the table's directory, of a file that already holds all of the new table.

    Until that rename the table holds the old text, so there is no moment at
    which it holds part of either. The new table keeps the old one's
    permissions, as a write in place did: 0o604 is a mode no usual umask
    gives a new file.
    """
    bench.build(bench.ledger(pass_row(bench.side)), today=FIRST_DAY)
    before = bench.table.read_bytes()
    beside = sorted(path.name for path in bench.table.parent.iterdir())
    bench.table.chmod(0o604)

    # Each rename, with what the two files held at that moment
    renames: list[tuple[Path, Path, bytes, bytes]] = []
    real_replace = os.replace

    def spying_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
        renames.append((Path(source), Path(destination), Path(source).read_bytes(), Path(destination).read_bytes()))
        real_replace(source, destination)

    monkeypatch.setattr(os, 'replace', spying_replace)
    bench.build(bench.ledger(pass_row(bench.side, wall_s=41.0, cpu_s=21.902)), today=LATER_DAY)

    assert len(renames) == 1
    source, destination, source_then, destination_then = renames[0]
    assert destination == bench.table
    assert source.parent == bench.table.parent
    assert destination_then == before
    assert source_then == bench.table.read_bytes() != before
    assert stat.S_IMODE(bench.table.stat().st_mode) == 0o604
    assert sorted(path.name for path in bench.table.parent.iterdir()) == beside


# ----------------------------------------------------------------------------
# (6) the sweep's own rows, merged as its relay merged them
# ----------------------------------------------------------------------------

#: The replay's examples and their declared tiers, as Validation/corpus/tiers.txt held them on 2026-10-29
SWEEP_DECLARED = {
    'nmr_liquids/hmqc_strychnine.py': 'minutes',
    'extremes/fluoroisooctane.py': 'hours',
    'dnp_sol/top_dnp/top_parameter_scan.py': 'minutes',
    'esr_liq_pulsed/relaxation_parafluorotoluene.py': 'minutes',
    'singlet_states/decoherence_bicyclopropylidene.py': 'hours',
    'esr_sol_pulsed/eseem_nitroxide_powder.py': 'seconds',
    'relaxation_theory/from_md/sucrose_eight_spins.py': 'hours',
    'nmr_proteins/noesyhsqc_ubiquitin_deut.py': 'hours',
}

#: Their Python rows of Validation/spintropy_runtimes.tsv as committed on 2026-10-09, before the sweep, one row a
#: line, with '|' for a tab
PYTHON_BEFORE = """
nmr_liquids/hmqc_strychnine.py|minutes|FAIL|144.0|142.976|2252.715|minutes|cpu|4720.8|cgroup|no|unavailable|1|28|sequential|2026-09-21
extremes/fluoroisooctane.py|hours|-|-|-|-|-|-|-|-|no|-|-|-|-|-
dnp_sol/top_dnp/top_parameter_scan.py|minutes|PASS|5493.0|5492.084|134271.924|hours|cpu|1300.2|cgroup|no|unavailable|1|28|sequential|2026-07-30
esr_liq_pulsed/relaxation_parafluorotoluene.py|minutes|PASS|1733.8|1732.606|9011.076|hours|cpu|3617.0|cgroup|no|unavailable|1|28|sequential|2026-07-30
singlet_states/decoherence_bicyclopropylidene.py|hours|-|-|-|-|-|-|3126.3|probe-lower-bound(highmem)|no|-|-|-|-|-
"""

#: Each Python row the relay settled, in the order it settled, one a line: the day attempts.tsv resolved it, its
#: stage, and the row as that stage's results.txt holds it
PYTHON_SETTLED = """
2026-10-15|3-python-minutes|FAIL|nmr_liquids/hmqc_strychnine.py|1|116.5|1200|1977.7|-|11|cgroup|oneoff|811.620|8|cpu
2026-10-15|6-python-hours|FAIL|extremes/fluoroisooctane.py|1|92.5|43200|4476.8|85.702|1|cgroup|oneoff|75.836|4|cpu
2026-10-15|6-python-hours|PASS|dnp_sol/top_dnp/top_parameter_scan.py|0|18515.8|43200|377.6|-|7|cgroup|oneoff|72540.923|4|cpu
2026-10-16|6-python-hours|TIMEOUT|esr_liq_pulsed/relaxation_parafluorotoluene.py|124|43201.9|43200|179260.6|-|51|cgroup|oneoff|43310.866|48|cpu
2026-10-18|6-python-hours|PASS|singlet_states/decoherence_bicyclopropylidene.py|0|4038.2|43200|171844.1|4032.683|51|cgroup|oneoff|5129.166|48|cpu
"""

#: The columns the replay checks
REPLAYED = ('status', 'measured_s', 'compute_s', 'cpu_s', 'measured_tier', 'tier_basis', 'cores', 'measured_on')

#: What each Python row must read after the replay, by the rules alone: its own run's clocks and none of an earlier
#: run's, a tier only from a PASS or a TIMEOUT (72540.923 and 5129.166 s of CPU are hours, and a TIMEOUT after
#: 43310.866 s is at least hours), and the day the relay first merged its run
PYTHON_AFTER = {
    'nmr_liquids/hmqc_strychnine.py': ('FAIL', '116.5', '-', '811.620', '-', '-', '8', '2026-10-15'),
    'extremes/fluoroisooctane.py': ('FAIL', '92.5', '85.702', '75.836', '-', '-', '4', '2026-10-15'),
    'dnp_sol/top_dnp/top_parameter_scan.py': ('PASS', '18515.8', '-', '72540.923', 'hours', 'cpu', '4', '2026-10-15'),
    'esr_liq_pulsed/relaxation_parafluorotoluene.py': (
        'TIMEOUT',
        '43201.9',
        '-',
        '43310.866',
        '>=hours',
        'bounded',
        '48',
        '2026-10-16',
    ),
    'singlet_states/decoherence_bicyclopropylidene.py': (
        'PASS',
        '4038.2',
        '4032.683',
        '5129.166',
        'hours',
        'cpu',
        '48',
        '2026-10-18',
    ),
}

#: Their MATLAB rows of Validation/matlab_runtimes.tsv as committed on 2026-10-09, before the sweep, laid out as
#: PYTHON_BEFORE is
MATLAB_BEFORE = """
esr_liq_pulsed/relaxation_parafluorotoluene.py|minutes|PASS|356.1|330.322|3929.813|hours|cpu|29315.8|cgroup|no|unavailable|1|28|sequential|2026-07-28|-
esr_sol_pulsed/eseem_nitroxide_powder.py|seconds|PASS|191.3|123.203|104.787|minutes|cpu|3042.1|cgroup|no|unavailable|23|1|parallel|2026-10-09|R2025b+shim
"""

#: MATLAB rows the relay settled, laid out as PYTHON_SETTLED is
MATLAB_SETTLED = """
2026-10-15|2-matlab-seconds|TIMEOUT|esr_sol_pulsed/eseem_nitroxide_powder.py|124|3600.4|3600|128.8|-|3|cgroup|oneoff|4.914|1|-
2026-10-16|5-matlab-hours|TIMEOUT|extremes/fluoroisooctane.py|124|43200.6|43200|8401.2|-|5|cgroup|oneoff|126936.938|4|R2025b+shim
2026-10-16|5-matlab-hours|FAIL|esr_liq_pulsed/relaxation_parafluorotoluene.py|1|356.4|43200|244729.6|293.496|49|cgroup|oneoff|5310.154|48|R2025b+shim
"""

#: Two later rows of the same stage, of 2026-10-18 and in the order they settled: one that lost its '+shim', and
#: one settled after it
MATLAB_SETTLED_AFTER_A_LOST_MARK = """
2026-10-18|5-matlab-hours|TIMEOUT|nmr_proteins/noesyhsqc_ubiquitin_deut.py|124|43200.9|43200|65136.3|-|33|cgroup|oneoff|1313528.653|32|R2025b
2026-10-18|5-matlab-hours|PASS|relaxation_theory/from_md/sucrose_eight_spins.py|0|4112.1|43200|124621.7|4047.109|33|cgroup|oneoff|118487.360|32|R2025b+shim
"""

#: What each MATLAB row must read after MATLAB_SETTLED, as PYTHON_AFTER, and with the release its own run reported
MATLAB_AFTER = {
    'esr_sol_pulsed/eseem_nitroxide_powder.py': (
        'TIMEOUT',
        '3600.4',
        '-',
        '4.914',
        '>=seconds',
        'bounded',
        '1',
        '2026-10-15',
        '-',
    ),
    'extremes/fluoroisooctane.py': (
        'TIMEOUT',
        '43200.6',
        '-',
        '126936.938',
        '>=hours',
        'bounded',
        '4',
        '2026-10-16',
        'R2025b+shim',
    ),
    'esr_liq_pulsed/relaxation_parafluorotoluene.py': (
        'FAIL',
        '356.4',
        '293.496',
        '5310.154',
        '-',
        '-',
        '48',
        '2026-10-16',
        'R2025b+shim',
    ),
}


@pytest.fixture
def python_sweep_bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """The Python builder, with the replay's examples on its roster."""
    yield from make_bench('python', monkeypatch, SWEEP_DECLARED)


@pytest.fixture
def matlab_sweep_bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """The MATLAB builder, with the replay's examples on its roster."""
    yield from make_bench('matlab', monkeypatch, SWEEP_DECLARED)


def seed(bench: Bench, rows: str) -> None:
    """Write the table as an earlier build left it: the builder's header, and these rows with '|' read as a tab."""
    lines = ['\t'.join(bench.module.HEADER), *(row.replace('|', '\t') for row in rows.split())]
    bench.table.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def replay(bench: Bench, settled: str) -> None:
    """Merge settled rows as the one-off sweep's relay does (`oneoff_sweep.write_rows`).

    Each row is appended to its stage's results.txt, and the table is then
    rebuilt from that stage's whole ledger, on the day the row settled and
    with no WORKERS, which the relay does not set.
    """
    for line in settled.split():
        day, stage, row = line.split('|', 2)
        ledger = bench.root / stage / 'results.txt'
        ledger.parent.mkdir(exist_ok=True)
        with ledger.open('a', encoding='utf-8') as handle:
            handle.write(row + '\n')
        bench.build(ledger, today=day, workers='-')


def replayed(bench: Bench, columns: tuple[str, ...], examples: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """These columns of these examples' rows, as the table now reads."""
    rows = bench.rows()
    return {example: tuple(rows[example][column] for column in columns) for example in examples}


def test_the_sweeps_python_rows_merged_as_its_relay_merged_them(python_sweep_bench: Bench) -> None:
    """Five Python rows of two stages, settled over three days, through a table that held their earlier runs."""
    bench = python_sweep_bench
    seed(bench, PYTHON_BEFORE)

    replay(bench, PYTHON_SETTLED)

    assert replayed(bench, REPLAYED, PYTHON_AFTER) == PYTHON_AFTER
    # fluoroisooctane, which failed in 92.5 s, is selected at its declared hours, as if never measured
    assert 'extremes/fluoroisooctane.py' in selected(bench.root, 'hours')
    assert 'extremes/fluoroisooctane.py' not in selected(bench.root, 'seconds')

    # A rebuild from both stages' whole ledgers, as a repair runs it, brings no new run and so changes nothing
    merged = bench.table.read_bytes()
    stages = (bench.root / stage / 'results.txt' for stage in ('3-python-minutes', '6-python-hours'))
    bench.build(*stages, today=LATER_DAY, workers='-')
    assert bench.table.read_bytes() == merged


def test_the_sweeps_matlab_rows_merged_as_its_relay_merged_them(matlab_sweep_bench: Bench) -> None:
    """Five MATLAB rows of two stages, one of which lost its '+shim', settled over three days."""
    bench = matlab_sweep_bench
    seed(bench, MATLAB_BEFORE)

    replay(bench, MATLAB_SETTLED)

    assert replayed(bench, (*REPLAYED, 'matlab_release'), MATLAB_AFTER) == MATLAB_AFTER
    merged = bench.table.read_bytes()

    # From the row that lost its mark on, every merge of its stage is refused and the table stays as it was
    for line in MATLAB_SETTLED_AFTER_A_LOST_MARK.split():
        with pytest.raises(SystemExit, match=r"noesyhsqc_ubiquitin_deut\.py has release 'R2025b'"):
            replay(bench, line)
        assert bench.table.read_bytes() == merged

    # Once that row reads R2025b+shim, a rebuild from both stages keeps the dates of the runs the table held
    hours = bench.root / '5-matlab-hours' / 'results.txt'
    hours.write_text(hours.read_text(encoding='utf-8').replace('|R2025b\n', '|R2025b+shim\n'), encoding='utf-8')
    bench.build(bench.root / '2-matlab-seconds' / 'results.txt', hours, today=LATER_DAY, workers='-')
    rows = bench.rows()
    assert {example: rows[example]['measured_on'] for example in MATLAB_AFTER} == {
        example: after[REPLAYED.index('measured_on')] for example, after in MATLAB_AFTER.items()
    }
    assert rows['nmr_proteins/noesyhsqc_ubiquitin_deut.py']['matlab_release'] == 'R2025b+shim'


# ----------------------------------------------------------------------------
# (7) upstream's release floor, and a build killed while it writes
# ----------------------------------------------------------------------------

#: Upstream's release check in existentials.m: the release it asks about, and the one its refusal names
UPSTREAM_RELEASE_CHECK = re.compile(
    r"isMATLABReleaseOlderThan\('(?P<asked>R\d{4}[ab])'\)\s*"
    r"error\('Spinach requires Matlab (?P<named>R\d{4}[ab]) or later\.'\);"
)


def release_before(release: str) -> str:
    """The MATLAB release before this one: two a year, a and then b."""
    year, half = int(release[1:5]), release[5]
    return f'R{year}a' if half == 'b' else f'R{year - 1}b'


def test_the_release_floor_is_the_one_upstreams_own_release_check_sets(matlab_bench: Bench) -> None:
    """A '+shim' says that the harness's shim answered upstream's release check.

    So a release below that check's floor, without the mark, cannot have run
    Spinach. The floor is read from existentials.m, never from the builder.
    """
    existentials = (MATLAB / 'kernel' / 'integrity' / 'existentials.m').read_text(encoding='utf-8')
    check = UPSTREAM_RELEASE_CHECK.search(existentials)
    assert check is not None and check['asked'] == check['named']
    floor = check['asked']
    # The harness puts its shim on the path for that refusal and no other
    fix_path = (ROOT / 'scripts' / 'matlab_benchmarks' / 'spinach_fix_path.m').read_text(encoding='utf-8')
    assert f"'Spinach requires Matlab {floor} or later.'" in fix_path

    def recorded(release: str) -> str | None:
        """The release read_ledger records for a PASS row that reports this one."""
        ledger = matlab_bench.ledger(ledger_row('matlab', 'PASS', 'x/pass.py', 40.3, 30.592, 21.130, 1, release))
        return matlab_runtimes.read_ledger(ledger)['x/pass.py'][-1]

    below = release_before(floor)
    with pytest.raises(SystemExit, match=re.escape(f'has release {below!r}')):
        recorded(below)
    assert recorded(f'{below}+shim') == f'{below}+shim'
    assert recorded(floor) == floor


#: A build in an interpreter of its own, killed by SIGKILL once it has written half of the text it writes into the
#: first file it opens for writing in the table's directory: the relay, ended by SLURM while it merged a stage
KILLED_WHILE_WRITING = """
import io
import os
import signal
import sys
from pathlib import Path

scripts, module_name, root, table, ledger = sys.argv[1:]
sys.path.insert(0, scripts)
builder = __import__(module_name)
builder.ROSTER = Path(root, 'Validation', 'corpus', 'roster.txt')
builder.TIER_MAP = Path(root, 'Validation', 'corpus', 'tiers.txt')
builder.EXAMPLES = Path(root, 'examples')
builder.MEM_PROBE = Path(root, 'memory_probe.tsv')
builder.TABLE = Path(table)
real_open = io.open


class KilledHalfway:
    def __init__(self, handle):
        self.handle = handle

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return self.handle.__exit__(*details)

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def write(self, text):
        self.handle.write(text[: len(text) // 2])
        self.handle.flush()
        os.fsync(self.handle.fileno())
        os.kill(os.getpid(), signal.SIGKILL)


def opening(file, mode='r', *args, **kwargs):
    handle = real_open(file, mode, *args, **kwargs)
    named = isinstance(file, (str, os.PathLike))
    if named and set(mode) & set('wax+') and Path(os.fspath(file)).parent == Path(table).parent:
        return KilledHalfway(handle)
    return handle


io.open = opening
builder.build([Path(ledger)], '1')
"""


def test_a_build_killed_while_it_writes_leaves_the_old_table(bench: Bench) -> None:
    """The failure as it happens: no exception and no clean-up, only a process that stops part-way through."""
    bench.build(bench.ledger(pass_row(bench.side)), today=FIRST_DAY)
    before = bench.table.read_bytes()
    ledger = bench.ledger(pass_row(bench.side, wall_s=41.0, cpu_s=21.902))

    arguments = [str(ROOT / 'scripts'), bench.module.__name__, str(bench.root), str(bench.table), str(ledger)]
    killed = subprocess.run(
        [sys.executable, '-I', '-c', KILLED_WHILE_WRITING, *arguments], capture_output=True, text=True, timeout=120
    )

    # Killed while it wrote, not before it began and not after it finished
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert bench.table.read_bytes() == before


#: One example's row in the ledgers of the 2026-07-24 run on an earlier workstation (committed on 2026-07-27),
#: written before the CPU and core columns existed (the first rows, for dnp_liquids/jdnp/system_specification.py,
#: of its Python seconds-tier parallel ledger and of the MATLAB twin), renamed to fit the roster
LEGACY_ROW = {
    'python': 'PASS|x/pass.py|0|1.2|900|45.6|0.001|2|cgroup|parallel',
    'matlab': 'PASS|x/pass.py|0|55.4|900|1108.2|0.088|4|cgroup|parallel',
}


def test_rebuilding_a_ledger_older_than_the_core_column_keeps_its_dates(bench: Bench) -> None:
    """A parallel row had one core whether or not its ledger said so, and the table holds that derived 1."""
    ledger = bench.ledger(LEGACY_ROW[bench.side])
    bench.build(ledger, today=FIRST_DAY)
    first = bench.table.read_bytes()

    bench.build(ledger, today=LATER_DAY)

    row = bench.rows()['x/pass.py']
    assert (row['cores'], row['cpu_s'], row['measured_on']) == ('1', '-', FIRST_DAY)
    assert bench.table.read_bytes() == first


@pytest.mark.parametrize('builds', ['one build', 'two builds'])
@pytest.mark.parametrize('status', ['PASS', 'FAIL', 'CAPPED'])
def test_a_re_measurement_that_printed_no_body_time_has_none_whatever_its_status(
    bench: Bench, status: str, builds: str
) -> None:
    """Not only a TIMEOUT prints no COMPUTE_S. In the sweep, top_parameter_scan's PASS and hmqc_strychnine's FAIL
    printed none either, and a CAPPED is killed before it could, so each keeps no earlier run's body time."""
    earlier = bench.ledger(pass_row(bench.side))
    later = bench.ledger(ledger_row(bench.side, status, 'x/pass.py', 41.0, None, 21.902, 1))

    # Both ledgers merged by one build, or each by a build of its own
    if builds == 'one build':
        bench.build(earlier, later, today=LATER_DAY)
    else:
        bench.build(earlier, today=FIRST_DAY)
        bench.build(later, today=LATER_DAY)

    row = bench.rows()['x/pass.py']
    assert (row['status'], row['measured_s'], row['compute_s']) == (status, '41.0', '-')


@pytest.mark.parametrize('differs', ['wall', 'cpu', 'cores', 'mode'])
def test_a_rerun_that_differs_in_one_clock_or_in_its_share_is_a_new_run(bench: Bench, differs: str) -> None:
    """The same wall time to a tenth of a second is not the same run when its CPU time differs, and so on."""
    bench.build(bench.ledger(pass_row(bench.side)), today=FIRST_DAY)
    rerun = ledger_row(
        bench.side,
        'PASS',
        'x/pass.py',
        40.4 if differs == 'wall' else 40.3,
        30.592,
        21.131 if differs == 'cpu' else 21.130,
        2 if differs == 'cores' else 1,
    )
    # The same clocks and cores, recorded in another mode
    if differs == 'mode':
        rerun = rerun.replace('|oneoff|', '|sequential|')

    bench.build(bench.ledger(rerun), today=LATER_DAY)

    assert bench.rows()['x/pass.py']['measured_on'] == LATER_DAY
