"""Master runtime table for the example corpus.

`Validation/corpus/tiers.txt` assigns every example a runtime tier, but
those tiers came from MATLAB timings on a different machine — they are the
*declared* cost, not the measured one. This script keeps the measured column
alongside it, so a later run can be diffed against the benchmark to spot a
regression or a speed-up.

    example                                declared  status  wall_s  compute_s  measured  workers
    fundamentals/exchange_coupling/...     seconds   PASS       0.7        0.4   seconds       28

The table is ACCUMULATIVE. A run that covers part of the corpus updates
those rows and leaves the rest alone, so the benchmark can be filled in
over several sessions rather than demanding one 24-hour sweep.

Each example is timed ONCE. A single measurement under batch load is noisy —
that is the deliberate trade, because re-timing an hours-tier example to
tighten an error bar costs hours and buys very little. Treat a 10% change as
noise and a 2x change as real.

`workers` and `mode` are recorded because they are what make the number
interpretable: a 20-way parallel batch inflates wall time through
memory-bandwidth and cache contention. Compare like with like, or re-run the
outlier alone.

`mode` says which machine the example actually got:

  parallel     one core, one BLAS thread, a 4 GB ceiling, sharing the box
               with NPROC-1 siblings
  sequential   every core outside the reserve and the whole memory budget,
               with the intra-example pool bounded by that core mask
  oneoff       a job of its own, on the cores its ledger row records, as
               `scripts/submit/slurm/oneoff.sbatch` runs each example

The same example can be several times faster in `sequential` for reasons that
have nothing to do with the code under test, so a table mixing modes is not
one benchmark. Rows carry the mode they were measured under; a run predating
the column reads `-`.

THREE time columns, and the difference between them is the whole reason the
MATLAB comparison can be trusted:

  measured_s   process wall time -- what you actually wait for, interpreter
               start-up and imports included
  compute_s    the example body alone, reported by run_example.py
  cpu_s        CPU time for the whole process tree, from the cgroup

`cpu_s` is the one that survives a change of machine share, and it is what
`measured_tier` and `tier_basis` are derived from. A wall time answers "how
long did this take on the cores it was given"; only the CPU time answers "how
much work is this", which is the question a tier is asking. The rule, and why
the core count cannot substitute for it, are in `scripts/lib/runtime_tiers.py`.

Python reaches the body in a fraction of a second; MATLAB needs seconds to
start and load Spinach. On an example that finishes in seconds, a
process-wall comparison would therefore report a large Python win that is
entirely interpreter start-up. `compute_s` is the honest column for
comparing the science; `measured_s` is the honest column for comparing what
a user waits for. Both are kept because both are true.

`measured_on` is the day of the build that first brought the row's run, and a
rebuild that brings the same run again keeps it, whatever it corrects beside
the run's clocks: the same run is one whose two clocks, and the cores and mode
they were read on, are the ones the table holds (`RUN_IDENTITY`). Dating by
the build would re-date every row of every ledger a build is given, and the
one-off sweep rebuilds a stage's whole ledger whenever one of its examples
settles.

The table is written whole or not at all: to a new file beside it, which is
then renamed over it (`write_table`).

    .venv/bin/python scripts/example_runtimes.py build            # merge the standard ledger
    .venv/bin/python scripts/example_runtimes.py build LEDGER...  # merge specific ledgers
    .venv/bin/python scripts/example_runtimes.py report           # tiers, and where they disagree
"""

from __future__ import annotations

import datetime
import os
import shutil
import sys
from pathlib import Path

# The tier rule is shared with matlab_runtimes.py rather than written twice:
# compare_corpus.py joins the two tables against each other, so a rule that
# drifted between them would show up as a finding about the port.
sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from corpus import py_paths  # noqa: E402
from runtime_tiers import BASES, cores_of, effective_tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The tables that are sources of truth live under Validation; a run's working
# state, its ledgers among them, lives under SCRATCH.
VALIDATION = ROOT / 'Validation'
SCRATCH = ROOT / 'SCRATCH'

CORPUS = VALIDATION / 'corpus'
ROSTER = CORPUS / 'roster.txt'
TIER_MAP = CORPUS / 'tiers.txt'
# The examples that batch runs held back for their memory. Only `report` reads
# it, to flag them, and a tree without the list flags none.
HIGHMEM = CORPUS / 'highmem.txt'
# SPINTROPY_RUNTIME_TABLE redirects the table off the tracked Validation/
# copy, as `scripts/oneoff_sweep.py` does for a sweep whose output root is not
# Validation/. `measured_tier` comes from `cpu_s`, which scales with the CPU,
# and the table has no host column, so rows merged here from another machine
# would re-tier examples for every later reader and leave no trace of which
# rows moved.
TABLE = Path(os.environ.get('SPINTROPY_RUNTIME_TABLE') or VALIDATION / 'spintropy_runtimes.tsv')

# An earlier memory probe of the corpus, taken on another machine: each example
# ran under a wall cap and a memory ceiling, and its row holds the peak it
# reached and how the run ended (OK, HIGHMEM, UNKNOWN or FAIL). `build` takes a
# peak from it only for a row that no run has measured one for
# (read_memory_probe).
MEM_PROBE = CORPUS / 'memory_probe.tsv'
# The ledger `build` merges when it is given none
LEDGER = SCRATCH / 'runs' / 'batch_results.txt'
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'


def table_rel(path: Path) -> str:
    """Path for a message: repo-relative where it can be, absolute otherwise.

    `relative_to` raises for a path outside the repo, and a redirected TABLE is
    exactly the case that can be one. A crash while formatting an error message
    hides the error it was formatting. Not named `rel`: `scan_gpu_declared`
    already binds that as a local, and a helper shadowed inside one function
    but not the others is a trap laid for whoever edits it next.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# What read_ledger yields per example:
#   status, wall_s, peak_mb, compute_s, peak_source, mode, cpu_s, cores, device
# Named once, because each widening of the tuple is a chance to shift a field
# into the column beside it.
LedgerRow = tuple[
    str, float | None, float | None, float | None, str | None, str | None, float | None, int | None, str | None
]

# Field 13 of a ledger row is the DEVICE the run itself reported (the header
# of scripts/submit/slurm/oneoff.sbatch says how each token is decided), and
# this is how it reads in the `gpu_used` column. A token not listed here is an
# error, not a guess.
GPU_USED = {'gpu': 'yes', 'gpu-fellback': 'fell-back', 'gpu-noline': 'no-gpu-line', 'cpu': 'no'}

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
]
UNKNOWN = '-'

# The columns that tell one run of an example from another: its wall and CPU
# clocks, and the cores and mode they were read on. A rebuild that leaves all
# four as the table holds them has brought the run the table already dates.
# Identical to matlab_runtimes.py's.
RUN_IDENTITY = ('measured_s', 'cpu_s', 'cores', 'mode')

# How an example asks for the GPU. Few do it directly, by importing CuPy;
# the rest can still land on the GPU because the KERNEL decides per operation
# via gpu_worthwhile(), which is why a static scan alone cannot answer the
# question and `gpu_used` is a separate, measured column.
GPU_TOKENS = ('cupy', 'to_gpu(', 'set_backend(', 'gpu_worthwhile(', 'is_gpu(')


def scan_gpu_declared() -> dict[str, bool]:
    """Does the example source itself reach for the GPU?

    Static, and deliberately so: it answers "was this written as a GPU
    example", which is a property of the file and does not need a run. Whether
    a given run actually dispatched to the GPU is a different question, and
    lives in `gpu_used`.
    """
    flags: dict[str, bool] = {}
    for path in EXAMPLES.rglob('*.py'):
        if path.name == '__init__.py':
            continue
        rel = path.relative_to(EXAMPLES).as_posix()
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        flags[rel] = any(token in text for token in GPU_TOKENS)
    return flags


def read_memory_probe() -> dict[str, tuple[str, str]]:
    """peak_gb/verdict per example, from MEM_PROBE, an earlier memory probe.

    The probe was a WATCHDOG: it killed a run that crossed its memory ceiling
    (HIGHMEM) or reached its wall cap (UNKNOWN), so such a row is a LOWER BOUND
    on the true peak, not the peak, and only an OK row is booked as a peak.
    That distinction is carried into the table as `peak_source` rather than
    being flattened away, because a lower bound compared against a MATLAB
    measurement would be a false comparison. A tree without the file has no
    fallback, and that is all.
    """
    probed: dict[str, tuple[str, str]] = {}
    if not MEM_PROBE.exists():
        return probed
    for line in MEM_PROBE.read_text().splitlines()[1:]:
        fields = line.split('\t')
        if len(fields) < 6:
            continue
        peak_gb, verdict, example = fields[0], fields[1], fields[5]
        try:
            peak_mb = f'{float(peak_gb) * 1024:.1f}'
        except ValueError:
            continue
        # A clean run measured the real peak; a killed one did not.
        source = 'probe' if verdict == 'OK' else f'probe-lower-bound({verdict.lower()})'
        probed[example] = (peak_mb, source)
    return probed


def read_roster() -> list[str]:
    """The Python column of the two-column roster -- see scripts/lib/corpus.py."""
    return py_paths(ROSTER)


def read_tier_map() -> dict[str, str]:
    """path|tier, and where a file appears twice the SLOWEST tier wins."""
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
    """STATUS|example|rc|elapsed|cap|peak_mb|compute_s -- trailing fields optional.

    A ledger written before timing was added carries three fields; one written
    before peak RSS was added carries five; one written before the body clock
    carries six. Those rows still tell us PASS/FAIL, so they are kept, with
    the missing measurements left UNKNOWN rather than invented.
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
        # Field 13 is the device the run reported, absent in an older ledger
        device = fields[12] if len(fields) > 12 and fields[12] else None
        if device is not None and device not in GPU_USED:
            raise SystemExit(f'{path}: {example} has device {device!r} in field 13, not one of {sorted(GPU_USED)}')
        results[example] = (
            status,
            number(3),
            number(5),
            number(6),
            src,
            mode,
            cpu_s,
            int(cores) if cores else None,
            device,
        )
    return results


def read_table() -> dict[str, dict[str, str]]:
    """Read the existing table, keyed on ITS OWN header rather than HEADER.

    A table written before a column was added is narrower, and matching the
    stored rows against the current HEADER positionally would shift every
    field one to the left and quietly corrupt every stored measurement. Reading the
    stored header and filling the absent columns with UNKNOWN keeps a
    widening cheap: old rows survive, and the new column fills in on the next
    run rather than being invented now.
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
    matlab_runtimes.py's.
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

    # Later ledgers win, EXCEPT that a row carrying no timing must never
    # clobber one that has a measurement -- otherwise re-running a subset with
    # an older harness silently erases the benchmark it was meant to extend.
    measured: dict[str, LedgerRow] = {}
    for ledger in ledgers:
        for example, (status, elapsed, peak, compute, src, mode, cpu, cores, device) in read_ledger(ledger).items():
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
                # device is not carried either: it is what THIS run reported.
            measured[example] = (status, elapsed, peak, compute, src, mode, cpu, cores, device)

    gpu_declared = scan_gpu_declared()
    probed = read_memory_probe()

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
            # Static, so it is always recomputed rather than carried over --
            # editing an example must move this column without a re-run.
            'gpu_declared': 'yes' if gpu_declared.get(example) else 'no',
            'gpu_used': prior.get('gpu_used', UNKNOWN),
            'workers': prior.get('workers', UNKNOWN),
            'cores': prior.get('cores', UNKNOWN),
            'mode': prior.get('mode', UNKNOWN),
            'measured_on': prior.get('measured_on', UNKNOWN),
        }

        # The watchdog probe is the fallback, never an override: a peak taken
        # from the batch run is a true peak, and the probe's may be a bound.
        if row['peak_rss_mb'] == UNKNOWN and example in probed:
            row['peak_rss_mb'], row['peak_source'] = probed[example]

        # Set when a ledger brings this row a run with a wall time
        remeasured = False
        if example in measured:
            status, elapsed, peak, compute, src, mode, cpu, cores, device = measured[example]
            row['status'] = status
            if elapsed is not None:
                row['measured_s'] = f'{elapsed:.1f}'
                # Both clocks are reset with the run: a TIMEOUT never reaches
                # run_example.py's final print, so it has a wall time and no
                # compute time. Three decimals, because the fastest bodies take tens of milliseconds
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
                remeasured = True
            if peak is not None:
                row['peak_rss_mb'] = f'{peak:.1f}'
                basis = src or 'batch'
                row['peak_source'] = basis if status != 'TIMEOUT' else f'{basis}-lower-bound(timeout)'
                # What the run itself said about the GPU (field 13). A ledger
                # without the field predates it, and every such run was on a
                # machine whose GPU no run could reach, recorded as
                # 'unavailable' rather than as a bare 'no'.
                row['gpu_used'] = GPU_USED[device] if device is not None else 'unavailable'
        elif row['measured_s'] != UNKNOWN:
            kept += 1

        # Derived here for every row, never carried over from the stored table:
        # the tier is a function of the columns beside it, so a change to the
        # rule reaches every row without re-running a single example
        if row['measured_s'] != UNKNOWN:
            # Filled from the mode where the run predates the column, so a row
            # carried over from a ledger without it is tiered on the same rule as
            # one measured today rather than on whether its ledger had the field.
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
    """Summarise TABLE: tiers and their bases, disagreements with the declared tier, memory and GPU use."""
    rows = read_table()
    if not rows:
        raise SystemExit(f'{table_rel(TABLE)} does not exist yet -- run `build` first.')

    held = set()
    if HIGHMEM.exists():
        held = {line.strip() for line in HIGHMEM.read_text().splitlines() if line.strip()}

    timed = [r for r in rows.values() if r['measured_s'] != UNKNOWN]
    print(f'{len(timed)} / {len(rows)} examples have a measured runtime\n')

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
    print(f'\n  total measured wall time: {total / 3600:.1f} h across {len(timed)} examples')

    disagree = [
        r for r in timed if r['declared_tier'] not in (UNKNOWN, r['measured_tier']) and r['measured_tier'] != UNKNOWN
    ]
    print(f'\nTAXONOMY vs MEASURED -- {len(disagree)} disagreements')
    print('(the taxonomy came from MATLAB timings on another machine, so it is')
    print(' the column expected to be wrong)\n')
    for r in sorted(disagree, key=lambda r: -float(r['measured_s']))[:25]:
        flag = '  [highmem, held back]' if r['example'] in held else ''
        print(
            f'  {r["declared_tier"]:>8s} -> {r["measured_tier"]:<8s} '
            f'{float(r["measured_s"]):9.1f}s  {r["example"]}{flag}'
        )
    if len(disagree) > 25:
        print(f'  ... and {len(disagree) - 25} more')

    print('\nSLOWEST 15 MEASURED')
    for r in sorted(timed, key=lambda r: -float(r['measured_s']))[:15]:
        print(f'  {float(r["measured_s"]):9.1f}s  {r["status"]:<7s} {r["example"]}')

    # Peak memory: true peaks, then lower bounds
    with_mem = [r for r in rows.values() if r['peak_rss_mb'] != UNKNOWN]
    exact = [r for r in with_mem if not r['peak_source'].endswith(')')]
    print(f'\nPEAK MEMORY -- {len(with_mem)} / {len(rows)} examples have a figure')
    print(f'  {len(exact)} are true peaks; {len(with_mem) - len(exact)} are LOWER BOUNDS')
    print('  (the watchdog probe kills anything crossing its ceiling, so those')
    print('   rows say "at least this much", not "this much")\n')
    for r in sorted(exact, key=lambda r: -float(r['peak_rss_mb']))[:10]:
        print(f'  {float(r["peak_rss_mb"]) / 1024:8.2f} GB  {r["example"]}')
    bounded = sorted(
        (r for r in with_mem if r['peak_source'].endswith(')')),
        key=lambda r: -float(r['peak_rss_mb']),
    )
    if bounded:
        print('\n  largest LOWER BOUNDS (true peak is higher):')
        for r in bounded[:5]:
            print(f'  >={float(r["peak_rss_mb"]) / 1024:7.2f} GB  {r["example"]}  [{r["peak_source"]}]')

    # GPU: which examples ask for it, and which runs used it
    declared = [r for r in rows.values() if r['gpu_declared'] == 'yes']
    used = [r for r in rows.values() if r['gpu_used'] == 'yes']
    print(f'\nGPU\n  {len(declared)} examples reach for the GPU in their own source')
    for r in sorted(declared, key=lambda r: r['example']):
        print(f'    {r["example"]}  (gpu_used: {r["gpu_used"]})')
    print(f'  {len(used)} runs actually dispatched to the GPU')
    if not used:
        print('  Where the corpus was first measured, nvidia-smi reported "Failed to')
        print('  initialize NVML: Insufficient Permissions", so no run there could.')
        print('  That is a machine admin question, not a code one.')


def main(argv: list[str]) -> int:
    """Run `build` or `report` as argv names; print the usage and return 2 for anything else."""
    if len(argv) < 2 or argv[1] not in ('build', 'report'):
        print(__doc__)
        return 2

    if argv[1] == 'report':
        report()
        return 0

    ledgers = [Path(a) for a in argv[2:]] or [LEDGER]
    for ledger in ledgers:
        if not ledger.exists():
            raise SystemExit(f'no such ledger: {ledger}')
    import os

    build(ledgers, os.environ.get('WORKERS', UNKNOWN))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
