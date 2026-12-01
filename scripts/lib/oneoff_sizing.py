"""How many cores, how much memory and how long each side of an example gets
in the one-off sweep: one general, conservative rule for every example, not a
size chosen example by example, computed from the example's two runtime rows
alone.

    sys.path.insert(0, 'scripts/lib')
    from oneoff_sizing import plan_example

    rows = {'python': <its row of Validation/spintropy_runtimes.tsv, or None>,
            'matlab': <its row of Validation/matlab_runtimes.tsv, or None>}
    tier, caps, size, budgets = plan_example(rows)

which is, step by step:

    tier = example_tier(rows, declared_tier(rows))
    caps = side_caps(rows, CAPS[tier])
    size = start_size(rows, caps)
    budgets = {side: budget_of(side, rows[side], size, caps[side]) for side in SIDES}

Every function here is pure: it reads the rows it is given and nothing else,
so the sweep and its tests size an example the same way. A job asks for its
time band plus BAND_SLACK_S (`band_of`), and for mb_per_core(size) MiB a core.

THE RULE
--------
A side's numbers come from its own row when that row measured them, and from
the other side's row, scaled by the ratio of the two languages over the
calibration sweep (below), when it did not. A FAIL or a CAPPED row's time
sets nothing, not a tier, a cap, a budget or a core count: it is the time to a
crash or to a kill, not what the side costs.

1. Memory (`side_memory_mb`). A PASS row's peak, or a TIMEOUT row's, a lower
   bound from a run that went the whole of its cap, which sizes as a measured
   peak does, times 1.25.
   Otherwise 1.25 times the larger of the row's own peak, if it has one, and
   the other side's peak times `MEMORY_RATIO`, which is applied only to a peak
   above one core's 4240 MB, the regime it was measured in: below it each
   language's peak is mostly its interpreter, which a ratio cannot scale.
   Nothing when neither side has a peak.
2. Need (`side_need_s`), CPU-seconds on the one-core clock that
   `runtime_tiers` tiers. A PASS row's cpu_s. A TIMEOUT row's:
   `TIMEOUT_GROWTH` (4; its comment gives the evidence) times its cpu_s, a
   lower bound, or the estimate below if larger. Otherwise an estimate: the
   other side's PASS cpu_s times `TIME_RATIO`.
3. Cap (`side_cap`). A PASS: the cap of its own tier, or, when its wall ran
   past that cap at the cores it had (`passed_past_tier_cap`), the cap on
   `CAP_LADDER` that holds its wall. A TIMEOUT: the next cap
   on `CAP_LADDER` above the one it ran to, at least the cap of its bound
   promoted one tier, as the selector promotes a bound. An estimate: the cap of
   the estimate's tier, at least the example's. Nothing measured: the
   example's tier cap. Then, whatever the basis, a cap holds the need over the
   top rung's 48 cores. So a cap exceeds 43,200 s (12 h) only for a side whose
   own last row is a PASS whose wall ran past 43,200 s or a TIMEOUT that ran
   to a cap of 43,200 s or more (its wall at most `CAP_REACHED_WITHIN_S` short
   of it), or for a side whose need exceeds
   48 x 43,200 = 2,073,600 CPU-seconds; and it never exceeds `CAP_LADDER[-1]`,
   86,400 s, one day, the longest cap a side is given. A side that ran that
   cap gets it again, and more cores. The PASS clause is there because a side
   can pass in 12 to 22 h under a one-day cap, and the cap of its tier,
   43,200 s, is shorter than its wall, so a plan from its row by the tier alone
   would kill it sooner than it passed.
4. Start size (`start_size`), one for both sides, so that their times compare
   like for like: the larger memory class at 5300 MB a core, 4 cores when
   neither side has a peak; at least each side's need over its cap (the CPU
   floor); at least the cores a TIMEOUT side ran at, or a PASS side whose wall
   ran past its tier's cap; on the ladder. An example below 8 cores with a
   MATLAB side that timed out, or passed past its tier's cap, starts at 8,
   since MATLAB's pool scales with its cores (`start_size` says more).
5. Budget (`budget_of`): a margin times a PASS row's work at the new size, at
   least 15 minutes and at most the side's cap; the cap itself for any other
   row.
6. In a sweep: a CAPPED side moves both sides one rung up, so that both still
   run at one size, and is final at the top rung, above which no size is
   offered (`capped_is_final`). When the example moves up, a PASS runs again
   at the new size, and so does a TIMEOUT that ran at one core, whose use of
   more cores was never measured; a FAIL keeps its verdict, and so does a
   TIMEOUT that ran at more cores than one (`reruns_when_moved_up` gives the
   evidence).

The ratios are 95th percentiles over the examples both sides passed in the
calibration sweep, one earlier sweep of the corpus, read from the two runtime
tables it left; each ratio's comment says which examples count.

THE SITE'S NUMBERS. LADDER's top, 48 cores, is one node of COSMOS's lu48
partition; MB_PER_CORE, 5300 MB, is the memory COSMOS gives a CPU by default;
TOP_RUNG_MB_PER_CORE is what one such node holds, shared out over its cores;
and COSMOS_SINCE is the date the runs moved to COSMOS. They are this site's,
and a reader on another cluster changes them here, beside the job script's own
`#SBATCH --mem-per-cpu=5300M` line.
"""

from __future__ import annotations

import math

from runtime_tiers import tier_of

SIDES = ('python', 'matlab')
# The sizes a side may run at, doubling, up to one whole node of this site's
# lu48 partition, 48 cores
LADDER = (1, 2, 4, 8, 16, 32, 48)
# The memory a job asks for a core: this site's default a CPU (COSMOS's
# DefMemPerCPU, 5300 MB)
MB_PER_CORE = 5300
# What one lu48 node holds for a job: about 238 GiB, 243,712 MiB (238.3 to
# 239.0 GiB measured available, against 48 x 5300 = 254,400 MiB). The top rung
# asks for it as 5077 MiB a core, 243,696 MiB
TOP_RUNG_MB_PER_CORE = 5077
MEMORY_HEADROOM = 1.25
UNMEASURED_CORES = 4
# The largest peak that one core holds at the headroom: 4240 MB
ONE_CORE_PEAK_MB = MB_PER_CORE / MEMORY_HEADROOM
CAPS = {'seconds': 3600, 'minutes': 10800, 'hours': 43200, 'unknown': 10800}
TIERS_IN_ORDER = ('seconds', 'minutes', 'hours')
# Each job asks for its band plus this, so that the job, not SLURM, records a
# timeout
BAND_SLACK_S = 600
# The caps a side can be given, in order: the three tiers' caps, then one day,
# the longest cap a side is given. Its job asks for 24 h 10 min, well inside
# lu48's MaxTime of 7 days
CAP_LADDER = (3600, 10800, 43200, 86400)
# A TIMEOUT row's wall ran past its cap by the kill's latency: by 0.3 to 2.7 s
# in all 175 TIMEOUT attempts of the calibration sweep, never short of it. A
# wall no more than this short of a cap still ran to it; a budget is a multiple
# of 300 s, so a budget's TIMEOUT never comes this close
CAP_REACHED_WITHIN_S = 5
# A side that ran out of time needs more than it used: at least this many times
# its CPU time. The four sides of the calibration sweep that ran out at the
# 12-hour cap and later passed needed 1.13, 3.19, 3.41 and 3.62 times the CPU
# time they had timed out at
TIMEOUT_GROWTH = 4
BANDS = (900, 3600, 10800, 43200) + CAP_LADDER[3:]
BUDGET_FLOOR_S = 900
BUDGET_STEP_S = 300
SETUP_S = {'python': 120, 'matlab': 300}
# The date the runs moved to this site, COSMOS: a row measured on or after it
# was measured here, and an older row on another machine (budget_of). Another
# site sets the date its own rows begin
COSMOS_SINCE = '2026-10-09'
# The 95th percentile of this side's peak over the other side's, over the
# examples both sides passed at equal cores in the calibration sweep where the
# other side's peak is above one core's 4240 MB
MEMORY_RATIO = {'python': 1.838, 'matlab': 2.183}
# The 95th percentile of this side's cpu_s over the other side's, over the
# examples both sides passed at equal cores in the same sweep where the other
# side's cpu_s is 3600 s or more, the hours tier, where alone an estimate can
# move a core count or a cap above 12 h
TIME_RATIO = {'python': 4.607, 'matlab': 1.396}


def number(text: str | None) -> float | None:
    """A table cell as a float, or None for '-', '' and anything else."""
    try:
        return float(text) if text not in (None, '', '-') else None
    except ValueError:
        return None


def other_side(side: str) -> str:
    """The other language."""
    return SIDES[1 - SIDES.index(side)]


def rung(cores: int) -> int:
    """The smallest size on the ladder that holds this many cores."""
    for size in LADDER:
        if size >= cores:
            return size
    return LADDER[-1]


def next_rung(cores: int) -> int:
    """One size up the ladder, or its top again."""
    larger = [size for size in LADDER if size > cores]
    return larger[0] if larger else LADDER[-1]


def capped_is_final(cores: int) -> bool:
    """A side CAPPED at the top rung keeps its verdict: there is no size above it."""
    return cores >= LADDER[-1]


def mb_per_core(cores: int) -> int:
    """The memory a job of this many cores asks for, in MiB a core: 5300, and
    at the top rung what one lu48 node holds, shared out."""
    return TOP_RUNG_MB_PER_CORE if cores >= LADDER[-1] else MB_PER_CORE


def reruns_when_moved_up(status: str, cores: int) -> bool:
    """Whether a side whose final attempt had this status, at this many cores,
    runs again when the other side's CAPPED moves the example a rung up.

    A PASS does, so that both sides of a comparison ran at one size, and so
    does a TIMEOUT at one core: in the calibration sweep the five such sides
    the move rescued had all timed out at one core, and none of the seven that
    had timed out at more cores passed (counted from that sweep's attempts). A
    FAIL keeps its verdict.
    """
    return status == 'PASS' or (status == 'TIMEOUT' and cores == 1)


def row_status(row: dict[str, str] | None) -> str:
    """A row's status, or '-' for a missing row."""
    return row.get('status', '-') if row else '-'


def own_peak_mb(row: dict[str, str] | None) -> tuple[float | None, bool]:
    """(peak, sizes) of one row: `sizes` for a PASS row's peak, and for a
    TIMEOUT row's, a lower bound from a run that went the whole of its cap,
    which sizes as a measured peak does; not for any other row's."""
    peak = number(row.get('peak_rss_mb')) if row else None
    if peak is None or peak <= 0:
        return None, False
    return peak, row_status(row) in ('PASS', 'TIMEOUT')


def side_memory_mb(side: str, rows: dict[str, dict[str, str] | None]) -> float | None:
    """The memory this side is sized for, in MB, headroom included; None when
    neither side has a peak."""
    peak, sizes = own_peak_mb(rows.get(side))
    if peak is not None and sizes:
        return MEMORY_HEADROOM * peak
    # Not measured whole: the larger of its own lower bound and the other
    # side's peak scaled by the measured ratio, above one core only
    other_peak, _ = own_peak_mb(rows.get(other_side(side)))
    scaled = MEMORY_RATIO[side] * other_peak if other_peak is not None and other_peak > ONE_CORE_PEAK_MB else None
    candidates = [value for value in (peak, scaled) if value is not None]
    return MEMORY_HEADROOM * max(candidates) if candidates else None


def measured_cpu_s(row: dict[str, str] | None) -> float | None:
    """CPU-seconds a PASS or TIMEOUT row measured, on the one-core clock (a
    TIMEOUT's a lower bound). A one-core PASS without cpu_s counts its wall.
    Any other row measured nothing."""
    status = row_status(row)
    if row is None or status not in ('PASS', 'TIMEOUT'):
        return None
    cpu = number(row.get('cpu_s'))
    if cpu is not None:
        return cpu
    wall = number(row.get('measured_s'))
    one_core = number(row.get('cores')) == 1 or row.get('mode') == 'parallel'
    return wall if status == 'PASS' and one_core else None


def side_need_s(side: str, rows: dict[str, dict[str, str] | None]) -> tuple[float | None, str]:
    """(CPU-seconds, basis) this side needs: basis `pass` or `timeout` from its
    own row, `estimate` from the other side's PASS alone, `none` otherwise."""
    own = rows.get(side)
    other = rows.get(other_side(side))
    other_cpu = measured_cpu_s(other) if row_status(other) == 'PASS' else None
    estimate = None if other_cpu is None else TIME_RATIO[side] * other_cpu
    cpu = measured_cpu_s(own)
    if cpu is not None and row_status(own) == 'PASS':
        return cpu, 'pass'
    # A TIMEOUT is one whether or not its row kept a cpu_s
    if row_status(own) == 'TIMEOUT':
        timed = [value for value in (None if cpu is None else TIMEOUT_GROWTH * cpu, estimate) if value is not None]
        return (max(timed) if timed else None), 'timeout'
    if estimate is not None:
        return estimate, 'estimate'
    return None, 'none'


def promoted(tier: str) -> str:
    """One tier up, as the selector promotes a lower bound; hours stays hours."""
    return TIERS_IN_ORDER[min(TIERS_IN_ORDER.index(tier) + 1, len(TIERS_IN_ORDER) - 1)]


def ran_to_cap(wall: float) -> int | None:
    """The cap on CAP_LADDER a TIMEOUT with this wall ran to, if any: the
    largest that the wall reached, or came within CAP_REACHED_WITHIN_S of."""
    reached = [cap for cap in CAP_LADDER if wall >= cap - CAP_REACHED_WITHIN_S]
    return reached[-1] if reached else None


def ladder_cap(seconds: float) -> int:
    """The smallest cap on CAP_LADDER that holds this many seconds, or its top."""
    for cap in CAP_LADDER:
        if cap >= seconds:
            return cap
    return CAP_LADDER[-1]


def passed_past_tier_cap(row: dict[str, str] | None) -> bool:
    """Whether a PASS row's wall ran longer than the cap of its own tier: the
    side passed under a larger cap, at the cores it had, so a cap or a core
    count that counted on it scaling into its tier's cap could kill it sooner
    than it passed."""
    cpu = measured_cpu_s(row)
    wall = number((row or {}).get('measured_s'))
    return row_status(row) == 'PASS' and cpu is not None and wall is not None and wall > CAPS[tier_of(cpu)]


def timeout_cap(row: dict[str, str]) -> int:
    """The cap after a TIMEOUT: the next on CAP_LADDER above the one it ran to,
    the top again after the top, and at least the cap of its bound promoted one
    tier."""
    reached = ran_to_cap(number(row.get('measured_s')) or 0.0)
    step_up = CAP_LADDER[0] if reached is None else ladder_cap(reached + 1)
    cpu = measured_cpu_s(row)
    bound = tier_of(cpu) if cpu is not None else 'seconds'
    return max(step_up, CAPS[promoted(bound)])


def side_cap(side: str, rows: dict[str, dict[str, str] | None], tier_cap: int) -> int:
    """This side's cap in seconds: from its own PASS or TIMEOUT, or else from
    the other side's PASS scaled by the measured ratio, at least tier_cap; and
    long enough for its need at the top rung. A PASS with a measured CPU time
    gets a cap that holds its wall, up to 86,400 s."""
    need, basis = side_need_s(side, rows)
    if basis == 'pass' and need is not None:
        cap = CAPS[tier_of(need)]
        # A PASS that ran past its tier's cap keeps a cap that holds its wall
        if passed_past_tier_cap(rows[side]):
            cap = ladder_cap(number((rows[side] or {}).get('measured_s')) or 0.0)
    elif basis == 'timeout':
        cap = timeout_cap(rows[side] or {})
    elif basis == 'estimate' and need is not None:
        cap = max(tier_cap, CAPS[tier_of(need)])
    else:
        cap = tier_cap
    # A need that 48 cores cannot finish within the cap raises the cap
    if need is not None and need / LADDER[-1] > cap:
        cap = ladder_cap(need / LADDER[-1])
    return cap


def side_caps(rows: dict[str, dict[str, str] | None], tier_cap: int) -> dict[str, int]:
    """Each side's cap, in seconds."""
    return {side: side_cap(side, rows, tier_cap) for side in SIDES}


def side_tier(row: dict[str, str] | None) -> str | None:
    """The tier one row puts its example in: a PASS row's own, a TIMEOUT
    row's bound promoted one tier, and none from any other row."""
    cpu = measured_cpu_s(row)
    if cpu is None:
        return None
    return promoted(tier_of(cpu)) if row_status(row) == 'TIMEOUT' else tier_of(cpu)


def example_tier(rows: dict[str, dict[str, str] | None], declared: str | None = None) -> str:
    """The slower of the two sides' tiers; else the declared tier; else
    `unknown`."""
    tiers = [tier for tier in (side_tier(rows.get(side)) for side in SIDES) if tier]
    if tiers:
        return max(tiers, key=TIERS_IN_ORDER.index)
    return declared if declared in TIERS_IN_ORDER else 'unknown'


def declared_tier(rows: dict[str, dict[str, str] | None]) -> str | None:
    """The tier the rows declare: the first side's declared_tier that names
    one (the two tables declare the same)."""
    for side in SIDES:
        tier = (rows.get(side) or {}).get('declared_tier')
        if tier not in (None, '', '-'):
            return tier
    return None


#: Where an example planned below it starts when its MATLAB side is long, since
#: MATLAB's pool scales with its cores (start_size).
LONG_MATLAB_CORES = 8


def start_size(rows: dict[str, dict[str, str] | None], caps: dict[str, int]) -> int:
    """The size both sides of an example start at: the larger memory class, 4
    cores when neither side has a peak, at least each side's CPU floor and the
    cores of each TIMEOUT side and of each PASS side whose wall ran past its
    tier's cap, on the ladder. An example planned at 2 cores because of its
    MATLAB side's need, or below 8 with a MATLAB side that timed out, starts at
    8: 2 cores give MATLAB one pool worker, no more than 1 core does (create.m's
    parpool(c,ncores-1)), and MATLAB's pool scales. So does one below 8 whose
    MATLAB side passed past its tier's cap: it is as long a MATLAB side as one
    that timed out."""
    memory = [value for value in (side_memory_mb(side, rows) for side in SIDES) if value is not None]
    cores = max(1, math.ceil(max(memory) / MB_PER_CORE)) if memory else UNMEASURED_CORES
    matlab_needs_two = False
    for side in SIDES:
        row = rows.get(side)
        need, _ = side_need_s(side, rows)
        # The CPU floor: the cores that fit the need in the side's cap
        if need is not None:
            floor = math.ceil(need / caps[side])
            cores = max(cores, floor)
            matlab_needs_two = matlab_needs_two or (side == 'matlab' and floor == 2)
        # A side that timed out, or passed past its tier's cap, never starts with fewer cores than it had
        if row_status(row) == 'TIMEOUT' or passed_past_tier_cap(row):
            cores = max(cores, int(number((row or {}).get('cores')) or 1))
    size = rung(cores)
    matlab_long = row_status(rows.get('matlab')) == 'TIMEOUT' or passed_past_tier_cap(rows.get('matlab'))
    if (size == 2 and matlab_needs_two) or (size < LONG_MATLAB_CORES and matlab_long):
        return LONG_MATLAB_CORES
    return size


def budget_of(side: str, row: dict[str, str] | None, cores: int, cap: int) -> int:
    """Seconds this side gets at this size, at most its cap: a margin times a
    PASS row's work, the cap for any other row."""
    wall = number(row.get('measured_s')) if row else None
    if row is None or row_status(row) != 'PASS' or wall is None:
        return cap
    cpu = number(row.get('cpu_s'))
    if cpu is not None:
        work = max(wall, cpu / cores)
    elif row.get('mode') == 'parallel':
        work = wall
    else:
        return cap
    # A row measured on this site takes a margin of 2; an older one, measured
    # on another machine, 3
    margin = 2 if row.get('measured_on', '') >= COSMOS_SINCE else 3
    budget = max(BUDGET_FLOOR_S, margin * work + SETUP_S[side])
    return int(min(cap, math.ceil(budget / BUDGET_STEP_S) * BUDGET_STEP_S))


def band_of(budget: int) -> int:
    """The shortest time band that holds a budget."""
    for band in BANDS:
        if band >= budget:
            return band
    return BANDS[-1]


def plan_example(rows: dict[str, dict[str, str] | None]) -> tuple[str, dict[str, int], int, dict[str, int]]:
    """(tier, caps, size, budgets) of one example: the rule's tier, each side's
    cap, the size both sides start at, and each side's budget at that size."""
    tier = example_tier(rows, declared_tier(rows))
    caps = side_caps(rows, CAPS[tier])
    size = start_size(rows, caps)
    budgets = {side: budget_of(side, rows.get(side), size, caps[side]) for side in SIDES}
    return tier, caps, size, budgets
