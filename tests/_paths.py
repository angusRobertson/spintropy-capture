"""Where the harness's tests find this repository and what is linked into it.

The root is found by SEARCHING upwards for its markers, `pyproject.toml` and
`src/spintropy`, rather than by counting directory levels, and a test that
cannot find it fails: a scan of a directory that is not there yields no files,
and an empty scan must never read as a pass.

`src` is the spintropy package, a git checkout beside this one linked here
(README.md, "Setup"). `Spinach-main-live` is MATLAB Spinach, as
scripts/sync_reference.py builds it.
"""

from __future__ import annotations

from pathlib import Path

_MARKERS = ('pyproject.toml', 'src/spintropy')


def project_root(start: str | Path | None = None) -> Path:
    """Walk upwards from *start* until every marker in _MARKERS is present."""
    here = Path(start if start is not None else __file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).exists() for marker in _MARKERS):
            return candidate
    raise RuntimeError(
        f'could not locate the harness root above {here}: no ancestor contains all of {_MARKERS}. '
        'Link the src/ of a spintropy checkout here first (README.md, "Setup").'
    )


ROOT = project_root()
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'
PACKAGE = ROOT / 'src' / 'spintropy'
MATLAB = ROOT / 'Spinach-main-live'
MATLAB_EXAMPLES = MATLAB / 'examples'
