"""The corpus roster: one row per example, two columns, two source trees.

`Validation/corpus/roster.txt` defines what the corpus IS. Every other corpus
artefact -- `tiers.txt`, `highmem.txt`, `infeasible.txt`, both runtime tables,
`capture_keys.tsv`, `parity_comparison.tsv`, the run ledger -- is keyed on its
**first** column and carries that column alone.

    dnp_liq/ccdnp/rates_main_text.py<TAB>dnp_liq/ccdnp/rates_main_text.py
    fundamentals/dcm_test.py<TAB>fundamentals/dcm_test.py

WHY THERE ARE TWO COLUMNS. The first names the `.py` under
`src/spintropy/examples/`, the second its MATLAB counterpart under
`Spinach-main-live/examples/`. One column cannot be trusted to name both,
because upstream renames things and the port need not follow at once, and a
list that assumed one path for both files would then point at nothing. So the
roster says both, explicitly, rather than hiding the difference behind a lookup
that has to be rebuilt every time upstream renames anything. While the two
trees agree on the layout, a row carries the same path twice.

BOTH COLUMNS CARRY THE `.py` EXTENSION, including the one naming the MATLAB
tree; the consumer swaps it. That is easy to get wrong when adding rows by
script: a `.m` in the second column resolves to nothing, silently, because
nothing reads the column without swapping first. The example rows above show
the convention.

AN EXAMPLE THAT NEVER HAD A `.m` IS LEFT OFF THE ROSTER. A Python-only example,
written for the port, has nothing to be compared against, ever, and a permanent
row for it would make the corpus claim coverage it cannot have. A row whose
`.m` upstream WITHDREW is different, because that state can end: it stays, and
says that it cannot be compared -- `capture_keys.py` gives it the verdict
`NOPAIR` and `instrument_examples.py` returns `FAIL: no .m counterpart` --
rather than being dropped and silently reducing what the corpus claims to
cover.

Shell callers do not import this module; they take `cut -f1` or `cut -f2`
directly, which is why the separator is a tab and why there is no header line.

The reference tree is not named here: each script that reads it names it.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
ROSTER = ROOT / 'Validation' / 'corpus' / 'roster.txt'
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'


class Row(NamedTuple):
    """One corpus entry, named in both trees."""

    py: str
    """Path of the example relative to `src/spintropy/examples/`."""

    m: str
    """Path of its MATLAB counterpart relative to `Spinach-main-live/examples/`,
    still carrying the `.py` suffix so that it is a drop-in key for anything
    that used to derive the `.m` name by suffix swap. One row names a file
    upstream has withdrawn; see the module docstring."""

    @property
    def m_file(self) -> str:
        """The counterpart's actual filename, `.m` suffix and all."""
        return self.m[: -len('.py')] + '.m'


def read_roster(path: Path | None = None) -> list[Row]:
    """Every roster row, in file order.

    Rows are returned as `(py, m)` pairs. A one-column line is an error rather
    than a row that quietly means "the same in both trees": the whole point of
    the second column is that the caller can no longer assume that.
    """

    rows = []
    for n, line in enumerate((path or ROSTER).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        fields = line.split('\t')
        if len(fields) != 2:
            raise ValueError(f'{path or ROSTER}:{n} has {len(fields)} column(s), expected 2: {line!r}')
        rows.append(Row(*fields))
    return rows


def py_paths(path: Path | None = None) -> list[str]:
    """Just the Python paths -- the key every other corpus artefact uses."""

    return [row.py for row in read_roster(path)]


def m_paths(path: Path | None = None) -> dict[str, str]:
    """Python path -> MATLAB counterpart path, still `.py`-suffixed."""

    return {row.py: row.m for row in read_roster(path)}
