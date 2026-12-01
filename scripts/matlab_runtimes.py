"""Master runtime table for the MATLAB Spinach example corpus.

The mirror of `scripts/example_runtimes.py`, writing the same columns, and
`matlab_release` after them, to `Validation/matlab_runtimes.tsv` so that
`scripts/compare_corpus.py` can join the two side by side. Examples are keyed
by their PYTHON path, because the corpus is defined once in
`Validation/corpus/roster.txt`, whose first column is that path and whose
second names the `.m` counterpart; keying both tables on the first is what
makes the join possible at all.

    .venv/bin/python scripts/matlab_runtimes.py build            # the standard ledger
    .venv/bin/python scripts/matlab_runtimes.py build LEDGER...  # specific ledgers
    .venv/bin/python scripts/matlab_runtimes.py report           # summarise

TWO TIME COLUMNS, AND WHY THE SECOND ONE IS NOT OPTIONAL
--------------------------------------------------------
    measured_s   process wall time, MATLAB start-up included
    compute_s    the example body alone, from tic/toc inside run_example.m

A `matlab -batch` process needs 14.8 s before it reaches the example -- 12.0
to start, 2.7 for run_spinach -- and holds 1366 MB at that point
(`BASELINE_WALL_S`, `BASELINE_RSS_MB`). Python's equivalents are 0.56 s and
69 MB.

Since many examples finish inside ten seconds, a comparison of
`measured_s` alone would report Python winning by an order of magnitude on
those while saying nothing whatever about the port. `compute_s`
is the column that compares the science. Both are kept because both are
true; neither is kept alone because either alone misleads.

The same caution applies to `peak_rss_mb`: subtract the 1366 MB floor before
concluding anything about an example's own appetite.

The table is ACCUMULATIVE, exactly as the Python one is: a run covering part
of the corpus updates those rows and leaves the rest.

A ROW IS DATED BY ITS RUN, NOT BY THE BUILD
-------------------------------------------
`measured_on` is the day of the build that first brought the row's run. A
rebuild that brings the same run again keeps it, whatever it corrects beside
the run's clocks: the same run is one whose two clocks, and the cores and
mode they were read on, are the ones the table holds (`RUN_IDENTITY`). Dating
by the build would re-date every row of every ledger a build is given, and the
one-off sweep rebuilds a stage's whole ledger whenever one of its examples
settles.

The table is written whole or not at all: to a new file beside it, which is
then renamed over it (`write_table`).
"""

from __future__ import annotations

import datetime
import os
import re
import shutil
import sys
from pathlib import Path

# Shared with example_runtimes.py, never re-derived here: compare_corpus.py
# joins the two tables, so a tier rule that drifted between them would be
# read as a difference between MATLAB and the port.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from corpus import m_paths, py_paths  # noqa: E402
from runtime_tiers import BASES, cores_of, effective_tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / 'Validation'
SCRATCH = ROOT / 'SCRATCH'

CORPUS = VALIDATION / 'corpus'
ROSTER = CORPUS / 'roster.txt'
TIER_MAP = CORPUS / 'tiers.txt'
# The examples that batch runs held back for their memory. Only `report` reads
# it, to flag them, and a tree without the list flags none.
HIGHMEM = CORPUS / 'highmem.txt'
# MATLAB_RUNTIME_TABLE redirects the table off the tracked Validation/ copy, as SPINTROPY_RUNTIME_TABLE
# does on the Python side. `scripts/oneoff_sweep.py` sets both together, because compare_corpus.py joins
# the two tables, and redirecting one alone would compare two different sweeps under a parity label
TABLE = Path(os.environ.get('MATLAB_RUNTIME_TABLE') or VALIDATION / 'matlab_runtimes.tsv')

# The ledger `build` merges when it is given none
LEDGER = SCRATCH / 'runs' / 'matlab_results.txt'
EXAMPLES = ROOT / 'Spinach-main-live' / 'examples'


def table_rel(path: Path) -> str:
    """Path for a message: repo-relative where it can be, absolute otherwise.

    A redirected TABLE can sit outside the repo, and `relative_to` raises for
    one that does -- a crash while formatting an error message hides the error
    it was formatting.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# What read_ledger yields per example:
#   status, wall_s, peak_mb, compute_s, peak_source, mode, cpu_s, cores, release
# Named once, because each widening of the tuple is a chance to shift a field
# into the column beside it.
LedgerRow = tuple[
    str, float | None, float | None, float | None, str | None, str | None, float | None, int | None, str | None
]

# Identical to example_runtimes.py's, so the two tables join column for
# column. A divergence here is a divergence in the comparison.
HEADER = [
    'example',
    'declared_tier',
    'status',
    'measured_s',
    'compute_s',
    'cpu_s',
    'measured_tier',
    'tier_basis',
    'peak_rss_mb',
    'peak_source',
    'gpu_declared',
    'gpu_used',
    'workers',
    'cores',
    'mode',
    'measured_on',
    # The MATLAB release that measured the row, as run_example.m reports it
    # (ledger field 13): R2026a, or R2025b+shim where the host's newest MATLAB
    # was older than R2026a and the harness answered upstream's R2026a release
    # check for it. `-` for every row measured before the column existed.
    'matlab_release',
]
UNKNOWN = '-'

# The columns that tell one run of an example from another: its wall and CPU
# clocks, and the cores and mode they were read on. A rebuild that leaves all
# four as the table holds them has brought the run the table already dates.
# Identical to example_runtimes.py's.
RUN_IDENTITY = ('measured_s', 'cpu_s', 'cores', 'mode')

# What field 13 may hold. Anything else is an error, not a guess.
RELEASE_TOKEN = re.compile(r'(?P<release>R\d{4}[ab])(?P<shim>\+shim)?')

# The oldest release that runs Spinach as it is: upstream's existentials.m
# refuses every older one, which runs Spinach only through the harness's
# release shim. So an older release without '+shim' is a ledger that lost the
# mark, and it is refused rather than recorded as a release that ran Spinach
# unshimmed. R<yyyy><a|b> has one width, so text order is release order.
UNSHIMMED_FLOOR = 'R2026a'

# How a MATLAB example asks for the GPU. `gpuArray` and `gpuDevice` are the
# real calls; `sys.enable={'gpu'}` is Spinach's own switch, which routes the
# kernel to the GPU without the example naming a CUDA function. As on the
# Python side this is a STATIC question -- whether a given run dispatched
# there is `gpu_used`, and is measured.
GPU_PATTERNS = (
    re.compile(r'\bgpuArray\b'),
    re.compile(r'\bgpuDevice\b'),
    re.compile(r"enable\s*=\s*\{[^}]*'gpu'"),
)

# The MATLAB process floor, carried as constants so the report can state what it is
# subtracting: `matlab -batch "disp('hello')"` took 12.0 s and 1342 MB, plus 2.7 s for run_spinach
BASELINE_WALL_S = 14.8
BASELINE_RSS_MB = 1366.0


def scan_gpu_declared() -> dict[str, bool]:
    """Does the .m example source itself reach for the GPU?

    Keyed by the PYTHON path, because that is what the roster and the join
    use. The roster supplies the counterpart's name rather than a suffix swap
    on this side's own tree: the two trees need not share a layout, so
    globbing here and deriving a `.py` key from the result would invent keys
    that nothing else in the corpus uses.
    """
    flags: dict[str, bool] = {}
    if not EXAMPLES.exists():
        return flags
    for key, counterpart in m_paths(ROSTER).items():
        path = EXAMPLES / (counterpart[: -len('.py')] + '.m')
        try:
            text = path.read_text(errors='replace')
        except OSError:
            continue
        flags[key] = any(pattern.search(text) for pattern in GPU_PATTERNS)
    return flags


def read_roster() -> list[str]:
    """The Python column of the two-column roster -- see scripts/lib/corpus.py."""
    return py_paths(ROSTER)


def read_tier_map() -> dict[str, str]:
    """path|tier, and where a file appears twice the SLOWEST tier wins.

    The declared tiers came from MATLAB timings in the first place, so on
    this side they are a statement about the same language -- but on another
    machine, so still not this box. `measured_tier` remains the truth.
    """
    order = {'seconds': 0, 'minutes': 1, 'hours': 2}
    tiers: dict[str, str] = {}
    if not TIER_MAP.exists():
        return tiers
    for line in TIER_MAP.read_text().splitlines():
        if '|' not in line:
            continue
        path, tier = line.strip().split('|', 1)
        if path not in tiers or order.get(tier, -1) > order.get(tiers[path], -1):
            tiers[path] = tier
    return tiers


def read_ledger(path: Path) -> dict[str, LedgerRow]:
    """STATUS|example|rc|elapsed|cap|peak_mb|compute_s.

    The same seven leading fields as a Python ledger row, so this reader and
    example_runtimes.py's stay interchangeable. NOPAIR rows -- a roster entry
    with no `.m` counterpart -- are kept: an absent counterpart is a fact about
    the corpus, not a reason to drop the row.
    """
    results: dict[str, LedgerRow] = {}
    if not path.exists():
        return results
    for line in path.read_text().splitlines():
        fields = line.strip().split('|')
        if len(fields) < 2:
            continue
        status, example = fields[0], fields[1]

        def number(index: int) -> float | None:
            if len(fields) <= index:
                return None
            try:
                return float(fields[index])
            except ValueError:
                return None

        # Field 8 names the basis of field 5, carried rather than flattened: 'cgroup' is the kernel's
        # exact charge for the whole tree, 'sampled' run_capped's 0.25 s poll of summed RSS, which
        # counts shared pages once per process and so overstates; an older ledger carries neither
        src = fields[8] if len(fields) > 8 and fields[8] else None
        # Field 10 is the run mode, left None in a ledger written before sequential mode existed
        # rather than inferred from the file's age
        mode = fields[9] if len(fields) > 9 and fields[9] else None
        # Fields 11 and 12 are CPU seconds and the core count, left None in an older ledger: an absent
        # CPU column makes the tier fall back to the wall clock, where 0 would tier the row `seconds`
        cpu_s = number(10)
        cores = number(11)
        # Field 13 is the release: absent in an older ledger, `-` when MATLAB died before reporting it
        release = fields[12] if len(fields) > 12 and fields[12] not in ('', '-') else None
        token = RELEASE_TOKEN.fullmatch(release) if release is not None else None
        if release is not None and token is None:
            raise SystemExit(f'{path}: {example} has release {release!r} in field 13, not R<yyyy><a|b>[+shim]')
        # A release older than the floor ran Spinach only through the shim
        if token is not None and token['shim'] is None and token['release'] < UNSHIMMED_FLOOR:
            raise SystemExit(
                f'{path}: {example} has release {release!r} in field 13, which is older than '
                f'{UNSHIMMED_FLOOR} and so can have run Spinach only through the release shim: '
                f'the row must read {release}+shim'
            )
        results[example] = (
            status,
            number(3),
            number(5),
            number(6),
            src,
            mode,
            cpu_s,
            int(cores) if cores else None,
            release,
        )
    return results


def read_table() -> dict[str, dict[str, str]]:
    """Read the existing table, keyed on ITS OWN header rather than HEADER.

    See the same function in example_runtimes.py: matching stored rows
    against a widened HEADER positionally would shift every field left and
    corrupt the measurements it was meant to preserve.
    """
    rows: dict[str, dict[str, str]] = {}
    if not TABLE.exists():
        return rows
    lines = TABLE.read_text().splitlines()
    if not lines:
        return rows

    stored = lines[0].split('\t')
    unknown = set(stored) - set(HEADER)
    if unknown:
        raise SystemExit(
            f'{table_rel(TABLE)} has columns this script does not know: '
            f'{sorted(unknown)}. A column was renamed or removed -- reconcile '
            f'it deliberately rather than letting the data be dropped.'
        )

    for line in lines[1:]:
        fields = line.split('\t')
        if len(fields) != len(stored):
            continue
        row = dict(zip(stored, fields))
        rows[fields[0]] = {column: row.get(column, UNKNOWN) for column in HEADER}
    return rows


def write_table(text: str) -> None:
    """Replace TABLE with text, whole or not at all.

    The text goes to a new file in TABLE's own directory, which is then
    renamed over TABLE: a rename within one directory is atomic, so a build
    killed part-way, or one whose write fails, leaves the table as it was.
    A write in place truncates the table before it writes, so a build stopped
    during the write would leave the table cut short. The new file takes the
    table's permissions, as a write in place would keep them. Identical to
    example_runtimes.py's.
    """
    temporary = TABLE.with_name(f'.{TABLE.name}.{os.getpid()}.tmp')
    try:
        # On disk before the rename, so that a crash cannot leave the renamed table empty
        with temporary.open('w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # The table's permissions, then one rename within its directory
        if TABLE.exists():
            shutil.copymode(TABLE, temporary)
        os.replace(temporary, TABLE)
    finally:
        # A write that failed leaves no file behind; after the rename there is none
        temporary.unlink(missing_ok=True)


def build(ledgers: list[Path], workers: str) -> None:
    """Merge the ledgers into TABLE, re-derive every row's tier, and report what changed."""
    roster = read_roster()
    declared = read_tier_map()
    existing = read_table()
    today = datetime.date.today().isoformat()

    # Later ledgers win, EXCEPT that a row carrying no measurement must never
    # clobber one that has one -- otherwise re-running a subset erases the
    # benchmark it was meant to extend.
    measured: dict[str, LedgerRow] = {}
    for ledger in ledgers:
        for example, (status, elapsed, peak, compute, src, mode, cpu, cores, release) in read_ledger(ledger).items():
            prior = measured.get(example)
            if prior is not None:
                # The body time is carried only with the wall time it was read
                # beside: a row with a wall time of its own is a run of its
                # own, and its body time, or the lack of one, is that run's
                if elapsed is None:
                    elapsed = prior[1]
                    compute = compute if compute is not None else prior[3]
                peak = peak if peak is not None else prior[2]
                src = src if src is not None else prior[4]
                mode = mode if mode is not None else prior[5]
                # cpu and cores are NOT filled in from a prior ledger: they
                # describe the machine share THIS run had, and carrying them
                # across would pair one run's CPU time with another's wall
                # time -- the exact confusion the columns exist to end. The
                # release is not carried either: it names THIS run's MATLAB.
            measured[example] = (status, elapsed, peak, compute, src, mode, cpu, cores, release)

    gpu_declared = scan_gpu_declared()

    fresh = same = kept = 0
    rows = []
    for example in roster:
        prior = existing.get(example, {})
        row = {
            'example': example,
            'declared_tier': declared.get(example, UNKNOWN),
            'status': prior.get('status', UNKNOWN),
            'measured_s': prior.get('measured_s', UNKNOWN),
            'compute_s': prior.get('compute_s', UNKNOWN),
            'cpu_s': prior.get('cpu_s', UNKNOWN),
            # NOT carried over: both are recomputed below from the columns
            # they depend on, for every row, whether or not this run touched
            # it. See the derivation after the merge.
            'measured_tier': UNKNOWN,
            'tier_basis': UNKNOWN,
            'peak_rss_mb': prior.get('peak_rss_mb', UNKNOWN),
            'peak_source': prior.get('peak_source', UNKNOWN),
            # Static, so always recomputed: editing an example must move this
            # column without needing a re-run.
            'gpu_declared': 'yes' if gpu_declared.get(example) else 'no',
            'gpu_used': prior.get('gpu_used', UNKNOWN),
            'workers': prior.get('workers', UNKNOWN),
            'cores': prior.get('cores', UNKNOWN),
            'mode': prior.get('mode', UNKNOWN),
            'measured_on': prior.get('measured_on', UNKNOWN),
            'matlab_release': prior.get('matlab_release', UNKNOWN),
        }

        # Set when a ledger brings this row a run with a wall time
        remeasured = False
        if example in measured:
            status, elapsed, peak, compute, src, mode, cpu, cores, release = measured[example]
            row['status'] = status
            if elapsed is not None and status != 'NOPAIR':
                row['measured_s'] = f'{elapsed:.1f}'
                # Both clocks are reset with the run: a TIMEOUT never reaches
                # run_example.m's final print, so it has a wall time and no
                # body time. Three decimals, because the fastest bodies take tens of milliseconds
                row['compute_s'] = f'{compute:.3f}' if compute is not None else UNKNOWN
                # Reset, not merged: a row re-measured on one core must not
                # keep the CPU time of a 28-core run, and vice versa.
                row['cpu_s'] = f'{cpu:.3f}' if cpu is not None else UNKNOWN
                row['cores'] = str(cores) if cores else UNKNOWN
                row['workers'] = workers
                # Stamped from the ledger, not from the environment: the mode
                # is a property of the run that produced the row, and merging
                # an old ledger must not relabel it with today's mode.
                row['mode'] = mode or UNKNOWN
                row['matlab_release'] = release or UNKNOWN
                remeasured = True
            if peak is not None and status != 'NOPAIR':
                row['peak_rss_mb'] = f'{peak:.1f}'
                basis = src or 'batch'
                row['peak_source'] = basis if status != 'TIMEOUT' else f'{basis}-lower-bound(timeout)'
                # A MATLAB ledger row reports no device (its field 13 is the
                # release), so every row given a peak here reads 'unavailable'
                row['gpu_used'] = 'unavailable'
        elif row['measured_s'] != UNKNOWN:
            kept += 1

        # Derived here for every row, never carried over from the stored table, so a
        # change to the rule reaches every row without re-running a single example
        if row['measured_s'] != UNKNOWN:
            cores = cores_of(
                int(row['cores']) if row['cores'] != UNKNOWN else None,
                row['mode'] if row['mode'] != UNKNOWN else None,
            )
            row['cores'] = str(cores) if cores is not None else UNKNOWN
            tiered = effective_tier(
                row['status'],
                float(row['measured_s']),
                float(row['cpu_s']) if row['cpu_s'] != UNKNOWN else None,
                cores,
            )
            # Only a PASS or a TIMEOUT is tiered: a FAIL's or a CAPPED's time
            # is not a runtime, and selection falls back to the declared tier
            if tiered is not None:
                row['measured_tier'], row['tier_basis'] = tiered

        # Dated by the run, not by the build: compared after the derivation,
        # because the table holds `cores` as derived
        if remeasured:
            if all(row[column] == prior.get(column) for column in RUN_IDENTITY):
                same += 1
            else:
                row['measured_on'] = today
                fresh += 1

        rows.append(row)

    write_table('\t'.join(HEADER) + '\n' + '\n'.join('\t'.join(r[c] for c in HEADER) for r in rows) + '\n')

    timed = sum(1 for r in rows if r['measured_s'] != UNKNOWN)
    print(f'wrote {table_rel(TABLE)} ({len(rows)} examples)')
    print(f'  {fresh} freshly measured, {same} the same runs the table held, {kept} carried over from an earlier run')
    print(f'  {timed} / {len(rows)} now have a measured runtime ({len(rows) - timed} still to benchmark)')


def report() -> None:
    """Summarise TABLE: tiers and their bases, start-up and body time, disagreements, memory and failures."""
    rows = read_table()
    if not rows:
        raise SystemExit(f'{table_rel(TABLE)} does not exist yet -- run `build` first.')

    held = set()
    if HIGHMEM.exists():
        held = {line.strip() for line in HIGHMEM.read_text().splitlines() if line.strip()}

    timed = [r for r in rows.values() if r['measured_s'] != UNKNOWN]
    computed = [r for r in rows.values() if r['compute_s'] != UNKNOWN]
    print(f'{len(timed)} / {len(rows)} examples have a measured runtime')
    print(f'{len(computed)} / {len(rows)} also have a body time\n')

    if not timed:
        return

    print('MEASURED TIER DISTRIBUTION (on the one-core clock)')
    for tier in ('seconds', 'minutes', 'hours', '>=seconds', '>=minutes', '>=hours', UNKNOWN):
        n = sum(1 for r in timed if r['measured_tier'] == tier)
        if n:
            label = 'no tier at all' if tier == UNKNOWN else tier
            print(f'  {n:5d}  {label}')

    print('\nWHAT EACH TIER RESTS ON')
    for basis, gloss in list(BASES.items()) + [(UNKNOWN, 'no basis recorded')]:
        n = sum(1 for r in timed if r['tier_basis'] == basis)
        if n:
            print(f'  {n:5d}  {basis:<8s} {gloss}')

    total = sum(float(r['measured_s']) for r in timed)
    overhead = BASELINE_WALL_S * len(timed)
    print(f'\n  total wall time:  {total / 3600:.1f} h across {len(timed)} examples')
    share = 100 * overhead / total
    print(f'  of which start-up: {overhead / 3600:.1f} h ({share:.0f}%), at {BASELINE_WALL_S}s a process')

    if computed:
        body = sum(float(r['compute_s']) for r in computed)
        print(f'  total body time:  {body / 3600:.1f} h across {len(computed)} examples')

    disagree = [
        r for r in timed if r['declared_tier'] not in (UNKNOWN, r['measured_tier']) and r['measured_tier'] != UNKNOWN
    ]
    if disagree:
        print(f'\nTAXONOMY vs MEASURED -- {len(disagree)} disagreements')
        print('(the taxonomy came from MATLAB timings on another machine)\n')
        for r in sorted(disagree, key=lambda r: -float(r['measured_s']))[:25]:
            flag = '  [highmem, held back]' if r['example'] in held else ''
            print(
                f'  {r["declared_tier"]:>8s} -> {r["measured_tier"]:<8s} '
                f'{float(r["measured_s"]):9.1f}s  {r["example"]}{flag}'
            )
        if len(disagree) > 25:
            print(f'  ... and {len(disagree) - 25} more')

    if computed:
        print('\nSLOWEST 15 BY BODY TIME (start-up excluded)')
        for r in sorted(computed, key=lambda r: -float(r['compute_s']))[:15]:
            print(f'  {float(r["compute_s"]):9.1f}s  {r["status"]:<7s} {r["example"]}')

    with_mem = [r for r in rows.values() if r['peak_rss_mb'] != UNKNOWN]
    if with_mem:
        print(f'\nMEMORY -- {len(with_mem)} measured, floor is {BASELINE_RSS_MB:.0f}MB before any science')
        print('  largest net of the floor:')
        for r in sorted(with_mem, key=lambda r: -float(r['peak_rss_mb']))[:10]:
            peak = float(r['peak_rss_mb'])
            print(f'    {peak:9.1f}MB  ({peak - BASELINE_RSS_MB:+9.1f}MB net)  {r["example"]}')

    bad = [r for r in rows.values() if r['status'] in ('FAIL', 'TIMEOUT', 'NOPAIR')]
    if bad:
        print(f'\nNOT PASSING -- {len(bad)}')
        for status in ('NOPAIR', 'FAIL', 'TIMEOUT'):
            n = sum(1 for r in bad if r['status'] == status)
            if n:
                print(f'  {n:5d}  {status}')


def main(argv: list[str]) -> int:
    """Run `build` or `report` as argv names; print the usage and return 2 for anything else."""
    # No implicit mode: `build` with no ledger merges the standard one (LEDGER), so a default of `build`
    # would turn a request for the usage into a rewrite of the tracked table, and which ledger is merged
    # has to be a deliberate choice. `example_runtimes.py` requires an explicit mode in the same way.
    if len(argv) < 2 or argv[1] not in ('build', 'report'):
        print(__doc__)
        return 2

    if argv[1] == 'report':
        report()
        return 0

    ledgers = [Path(a) for a in argv[2:]] or [LEDGER]
    missing = [p for p in ledgers if not p.exists()]
    if missing:
        raise SystemExit('no such ledger: ' + ', '.join(str(p) for p in missing))
    # WORKERS is what makes a wall time interpretable. A build that is not
    # told it records UNKNOWN, rather than a guess at the load.
    import os

    workers = os.environ.get('WORKERS', UNKNOWN)
    build(ledgers, workers)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
