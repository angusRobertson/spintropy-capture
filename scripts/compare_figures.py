"""Pair the figures both sides saved: a side-by-side composite for each pair, and a check that none lacks a partner.

WHAT IT DOES
    A capture run saves an example's figures on both sides. The Python runner
    (scripts/run_example.py) saves the open figures at each plt.show(), and
    those still open when the example ends, into <root>/python-plots/. The MATLAB
    runner (scripts/matlab_benchmarks/run_example.m) saves the figures open
    when the example ends into <root>/matlab-plots/. Both name a figure
    <capture key>_fig<NNN>.png, numbered in the order it was saved. The
    capture key is the example's roster path with '/' replaced by '__' and no
    extension, as in nmr_liquids__cosy90_rotenone_fig001.png.

    For every file name that both sides hold, this writes one composite,
    <root>/figureComparison/<that file name>: MATLAB's figure on the left and
    Python's on the right, each under a caption that gives its side, its size
    in pixels and when it was saved. A person or an agent then pages through
    one folder and sees each pair at a glance.

THE CHECK
    An example that passed on both sides should have saved the same figures
    on both. So the script lists every example whose two sides hold different
    file names, in two groups:

      * examples that passed on both sides, or whose status is not known.
        These fail the check: one runner, or one side of the example, loses
        or adds a figure;
      * examples where a side did not pass. A side that timed out or failed
        may have saved nothing, so these do not fail the check.

    A side's status is the `status` column of the root's runtime table,
    <root>/spintropy_runtimes.tsv for Python and <root>/matlab_runtimes.tsv
    for MATLAB, read from the row whose roster path gives the example's
    capture key. A root without a table has no status to read, and every
    difference then fails.

    The table holds the status of the last run that reached a verdict, and
    the folders hold whatever was last saved under each name. After a sweep
    started with its tables and without --keep-captures, both are that
    sweep's.

    Whether two paired figures show the same thing is for the reader of the
    composites to judge. The script compares file names, not pictures.

USAGE, from the repository root
    .venv/bin/python scripts/compare_figures.py [ROOT ...] [--plan] [--only PATTERN] [--out DIR]

    ROOT        an output root of a capture run, laid out as Validation/ is.
                Default: Validation. A GPU sweep's root is ValidationGPU.
    --plan      print the pairing and the check, and write nothing.
    --only      compose only the file names this shell pattern matches,
                as in --only '*__noesy_*'. The check still covers every example.
    --out       write the composites here, not into <root>/figureComparison.
                Takes one ROOT only, and no folder inside a figure folder.

    It runs in one process and does no numerics: 640 pairs took 118 s of one
    core and 660 MB at their peak. On a cluster it still belongs in a job:

    bash scripts/submit/slurm/submit.sh -c 1 -t 0:30:00 scripts/submit/slurm/job.sbatch -- \\
        .venv/bin/python scripts/compare_figures.py Validation

HOW A PAIR IS MADE
    By file name alone. The Python runner puts three families of examples in
    subfolders of python-plots/ (slosh_test/, diffusion_test/ and flow_test/), so
    both sides are searched through every subfolder, and the composite keeps
    only the file name. Two files of one name on one side cannot be paired,
    so that root is refused, with both paths named.

    A pair is the same figure only if both sides saved their figures in the
    same order. When an example's two sides hold different file names, the
    numbering may not line up, so each of that example's composites says so
    in red under its title. One difference is explained and carries no such
    line: a side known not to have passed, whose file names are the first of
    the other side's. Both runners number an example's figures as it saves
    them, so a run that ended early saved the same figures under the same
    names until it stopped.

    The capture key keeps the example's folders, so two examples of one file
    name in different folders, such as kinetics/glucose_exsy_a and
    fitting/nmr_kinetics/glucose_exsy_a, never share a figure's name.

THE NOTES UNDER A COMPOSITE
    Some examples' figures differ between the two sides without a defect,
    and their composites say why, in blue under the two figures. Each reason
    is read from a list of roster paths beside the corpus definitions, one
    path a line, where a line that starts with # is a comment:

      * Validation/corpus/nondeterministic_examples.txt, the examples that
        draw random numbers: the two sides started from different random
        draws;
      * Validation/corpus/unreproducible_optimisations.txt, the optimisations
        whose final result is not reproducible: the list's header says how
        that was measured;
      * Validation/corpus/partly_nondeterministic_examples.txt, the examples
        that are compared and still draw a figure from a random number, a
        solver's free choice or a clock: the line above each row says which.

    A list that cannot be read refuses every root.

THE COMPOSITE
    Neither figure is resampled: each is placed pixel for pixel, at the size
    its side saved it, on a white canvas. The two sides size a figure
    differently, so the two halves rarely match in width or height. A
    transparent pixel shows the white behind it. A file of sixteen bits a
    channel is shown at eight.

WHAT IT LEAVES ALONE
    It reads the two figure folders and the two runtime tables, and writes
    only composites. A composite left by an earlier run whose pair is gone is
    reported, except under --plan, and never removed. The dates in the
    captions are the files' own, so a figure an earlier run saved, and this
    run did not replace, shows by its date.

EXIT STATUS
    0   every chosen pair was composed (or planned), and the check passed;
    1   the check failed: an example whose sides hold different figures
        passed on both, or has no known status;
    2   a root or the command line was refused, or a figure could not be read
        or a composite written.

    With several roots, or when both happen, the highest applies: 2 does not
    say whether the check passed.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import os
import re
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import matplotlib.style
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import imread

#: The folder of each side's figures under an output root, and the composites' folder.
MATLAB_FOLDER = 'matlab-plots'
PYTHON_FOLDER = 'python-plots'
COMPOSITE_FOLDER = 'figureComparison'

#: Each side's runtime table under an output root, whose `status` column says how a run ended.
MATLAB_TABLE = 'matlab_runtimes.tsv'
PYTHON_TABLE = 'spintropy_runtimes.tsv'

#: The status of a run that passed, and the mark of no status: the tables' own for a row no run has
#: filled, and this script's for an example no table names.
PASSED = 'PASS'
UNKNOWN = '-'

#: The name both runners give a figure: the example's capture key, then the figure's number.
FIGURE_NAME = re.compile(r'^(?P<example>.+)_fig(?P<number>[0-9]+)\.png$')

#: The corpus definitions, beside this script's repository.
CORPUS = Path(__file__).resolve().parent.parent / 'Validation' / 'corpus'

#: Each list of examples whose figures differ without a defect, with the lines its composites carry.
FOOTNOTE_LISTS = (
    (
        CORPUS / 'nondeterministic_examples.txt',
        ('The two sides started from different random draws, so their figures differ without a defect.',),
    ),
    (
        CORPUS / 'unreproducible_optimisations.txt',
        (
            'This optimisation ends on a flat optimum, where its final result is not reproducible:',
            'it differs between MATLAB and Python, and in Python alone after a one-ulp change to its guess.',
        ),
    ),
    (
        CORPUS / 'partly_nondeterministic_examples.txt',
        (
            'Part of this example is not reproducible (random numbers, a free choice of the solver, or a clock),',
            'so a figure of it may differ without a defect; its other results are compared.',
        ),
    ),
)

#: The composite's layout, in pixels. One pixel of a figure is one pixel of the composite.
DOTS_PER_INCH = 100
MARGIN = 20
TITLE_HEIGHT = 34
NOTE_HEIGHT = 24
CAPTION_HEIGHT = 26
FOOTNOTE_HEIGHT = 24
MINIMUM_PANEL_WIDTH = 460

#: The exit statuses, by what went wrong.
EXIT_CHECK_FAILED = 1
EXIT_REFUSED = 2


@dataclass(frozen=True)
class Pair:
    """One file name both sides hold, with each side's file and what to say about the pair.

    The note warns, under the title; each footnote explains, under the figures.
    """

    name: str
    matlab: Path
    python: Path
    note: str
    footnotes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pairing:
    """What two figure folders hold: the pairs, and each example whose sides hold different file names."""

    pairs: list[Pair]
    matlab_only: list[str]
    python_only: list[str]
    differing: dict[str, tuple[list[str], list[str]]]


def figures_by_name(folder: Path) -> dict[str, Path]:
    """Every PNG under a folder, through its subfolders, by file name.

    Raises ValueError when two files share a name, because a pair is made by
    file name and one of the two would be dropped without a word.
    """
    found: dict[str, Path] = {}
    for path in sorted(folder.rglob('*.png')):
        if path.name in found:
            raise ValueError(f'two figures are named {path.name}: {found[path.name]} and {path}')
        found[path.name] = path
    return found


def example_of(name: str) -> str:
    """The example a figure's file name belongs to; the whole stem when a runner did not name it."""
    match = FIGURE_NAME.match(name)
    return match['example'] if match else Path(name).stem


def capture_key_of(roster_path: str) -> str:
    """An example's capture key: its roster path with '/' replaced by '__' and no extension."""
    return os.path.splitext(roster_path)[0].replace('/', '__')


def read_footnotes() -> dict[str, tuple[str, ...]]:
    """The footnote lines of each example some list names, by capture key, in the order of FOOTNOTE_LISTS.

    Raises OSError when a list cannot be read.
    """
    footnotes: dict[str, tuple[str, ...]] = {}
    for listing, lines in FOOTNOTE_LISTS:
        # One roster path a line; blank lines and comments name nothing
        for line in listing.read_text().splitlines():
            roster_path = line.strip()
            if roster_path and not roster_path.startswith('#'):
                key = capture_key_of(roster_path)
                footnotes[key] = (*footnotes.get(key, ()), *lines)
    return footnotes


def names_by_example(names: set[str]) -> dict[str, list[str]]:
    """File names grouped by the example they belong to, each group sorted."""
    grouped: dict[str, list[str]] = {}
    for name in sorted(names):
        grouped.setdefault(example_of(name), []).append(name)
    return grouped


def pair_figures(
    matlab_folder: Path, python_folder: Path, footnotes: dict[str, tuple[str, ...]] | None = None
) -> Pairing:
    """Pair the two folders' figures by file name, and list each example whose sides differ.

    footnotes gives, by capture key, what each pair of that example says under its figures.
    """
    matlab_figures = figures_by_name(matlab_folder)
    python_figures = figures_by_name(python_folder)

    # An example whose sides hold different file names may have numbered its figures differently
    matlab_names = names_by_example(set(matlab_figures))
    python_names = names_by_example(set(python_figures))
    differing = {
        example: (matlab_names.get(example, []), python_names.get(example, []))
        for example in sorted(matlab_names.keys() | python_names.keys())
        if matlab_names.get(example) != python_names.get(example)
    }

    # Pair every file name both sides hold, with a note where its example's sides differ
    pairs = []
    for name in sorted(matlab_figures.keys() & python_figures.keys()):
        note = ''
        if example_of(name) in differing:
            held_matlab, held_python = differing[example_of(name)]
            note = (
                f'figures saved of this example: MATLAB {len(held_matlab)}, Python {len(held_python)}; '
                'these two may not be the same figure'
            )
        explained = (footnotes or {}).get(example_of(name), ())
        pairs.append(Pair(name, matlab_figures[name], python_figures[name], note, explained))

    return Pairing(
        pairs=pairs,
        matlab_only=sorted(matlab_figures.keys() - python_figures.keys()),
        python_only=sorted(python_figures.keys() - matlab_figures.keys()),
        differing=differing,
    )


def statuses_by_example(table: Path) -> dict[str, str]:
    """How each example's run ended, by the example's capture key.

    Empty when the table is absent or has no rows. Two rows of one example
    give their statuses joined by `/`, which is not a pass unless both are; a
    row no run has filled adds nothing to a join that has another status.
    Raises ValueError for a table whose rows lack either column, or a row
    that is cut short.
    """
    if not table.is_file():
        return {}

    # Read the rows, and refuse a table that lacks either column
    with table.open(newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    if rows and not {'example', 'status'} <= rows[0].keys():
        raise ValueError(f'{table} has no `example` and `status` columns')

    # Gather the statuses of each example, by the key its figures are named by
    statuses: dict[str, set[str]] = {}
    for row in rows:
        if row['example'] is None or row['status'] is None:
            raise ValueError(f'{table} has a row that is cut short: {row}')
        statuses.setdefault(capture_key_of(row['example']), set()).add(row['status'])
    return {example: '/'.join(sorted(found - {UNKNOWN} or found)) for example, found in statuses.items()}


def read_pixels(path: Path) -> np.ndarray:
    """A PNG as rows by columns by four bytes: red, green, blue and opacity."""
    # imread gives a PNG as floats in [0, 1]; for a file of eight bits a channel, rounding returns its bytes
    pixels = np.rint(imread(path) * 255).astype(np.uint8)

    # A greyscale file has no colour axis, and an opaque one no fourth channel
    if pixels.ndim == 2:
        pixels = np.stack([pixels, pixels, pixels], axis=-1)
    if pixels.shape[2] == 3:
        opaque = np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
        pixels = np.concatenate([pixels, opaque], axis=-1)
    return pixels


def caption_of(side: str, path: Path, pixels: np.ndarray) -> str:
    """One line for a panel: the side, the figure's width and height, and when its file was saved."""
    saved = datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
    return f'{side}  |  {pixels.shape[1]} x {pixels.shape[0]} px  |  saved {saved}'


def panels_of(pair: Pair) -> list[tuple[str, Path]]:
    """The composite's panels from left to right: each side's name and its figure."""
    return [('MATLAB', pair.matlab), ('Python', pair.python)]


def compose(pair: Pair, target: Path) -> None:
    """Write one composite: MATLAB's figure on the left, Python's on the right, neither resampled."""
    (matlab_side, matlab_path), (python_side, python_path) = panels_of(pair)
    matlab_pixels = read_pixels(matlab_path)
    python_pixels = read_pixels(python_path)

    # Each panel is as wide as its figure, and never too narrow for its caption
    matlab_panel_width = max(matlab_pixels.shape[1], MINIMUM_PANEL_WIDTH)
    python_panel_width = max(python_pixels.shape[1], MINIMUM_PANEL_WIDTH)
    header_height = TITLE_HEIGHT + (NOTE_HEIGHT if pair.note else 0) + CAPTION_HEIGHT
    figures_height = max(matlab_pixels.shape[0], python_pixels.shape[0])
    width = MARGIN + matlab_panel_width + MARGIN + python_panel_width + MARGIN
    height = header_height + figures_height + MARGIN + FOOTNOTE_HEIGHT * len(pair.footnotes)

    # The reader's own matplotlib settings must not crop, tint or re-typeset the composite
    with matplotlib.style.context('default'):
        # A white canvas of the composite's size, drawn off screen; the half pixel keeps a
        # size that is not exact in inches from losing its last row or column
        figure = Figure(
            figsize=((width + 0.5) / DOTS_PER_INCH, (height + 0.5) / DOTS_PER_INCH),
            dpi=DOTS_PER_INCH,
            facecolor='white',
        )
        FigureCanvasAgg(figure)

        # The header: the file name, then the note when there is one
        figure.text(
            0.5, 1 - TITLE_HEIGHT / 2 / height, pair.name, ha='center', va='center', fontsize=13, fontweight='bold'
        )
        if pair.note:
            figure.text(
                0.5,
                1 - (TITLE_HEIGHT + NOTE_HEIGHT / 2) / height,
                pair.note,
                ha='center',
                va='center',
                fontsize=10,
                color='red',
            )

        # Each panel: its caption, centred over it, and its figure, centred in it under the header
        caption_centre = 1 - (header_height - CAPTION_HEIGHT / 2) / height
        matlab_left = MARGIN
        python_left = MARGIN + matlab_panel_width + MARGIN
        for side, path, pixels, left, panel_width in (
            (matlab_side, matlab_path, matlab_pixels, matlab_left, matlab_panel_width),
            (python_side, python_path, python_pixels, python_left, python_panel_width),
        ):
            figure.text(
                (left + panel_width / 2) / width,
                caption_centre,
                caption_of(side, path, pixels),
                ha='center',
                va='center',
                fontsize=10,
            )

            # figimage places an array by its lower left corner, in pixels from the canvas's lower left
            figure.figimage(
                pixels,
                xo=left + (panel_width - pixels.shape[1]) // 2,
                yo=height - header_height - pixels.shape[0],
                origin='upper',
                interpolation='nearest',
            )

        # The footnotes, one a line, under the figures and their margin
        for line_number, footnote in enumerate(pair.footnotes):
            footnote_centre = header_height + figures_height + MARGIN + (line_number + 0.5) * FOOTNOTE_HEIGHT
            figure.text(
                0.5, 1 - footnote_centre / height, footnote, ha='center', va='center', fontsize=10, color='blue'
            )

        # Written beside the target and renamed, so no file under a composite's name is ever half written
        partial = target.with_name(target.name + '.part')
        try:
            figure.savefig(partial, format='png', dpi=DOTS_PER_INCH)
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)


def check(
    pairing: Pairing, matlab_status: dict[str, str], python_status: dict[str, str]
) -> tuple[list[str], list[str]]:
    """Sort the examples whose sides differ: those that fail the check, and those a side did not pass.

    Each entry is one printable line: the example, then for each side how many
    figures it holds and how its run ended.
    """
    failing: list[str] = []
    excused: list[str] = []
    for example, (held_matlab, held_python) in pairing.differing.items():
        ended_matlab = matlab_status.get(example, UNKNOWN)
        ended_python = python_status.get(example, UNKNOWN)
        line = f'{example}  MATLAB {len(held_matlab)} ({ended_matlab})  Python {len(held_python)} ({ended_python})'

        # Only a side that is known not to have passed explains a missing figure
        did_not_pass = any(ended not in (PASSED, UNKNOWN) for ended in (ended_matlab, ended_python))
        (excused if did_not_pass else failing).append(line)
    return failing, excused


def stopped_early(held_matlab: list[str], held_python: list[str], ended_matlab: str, ended_python: str) -> bool:
    """Whether an example's sides differ only because one run ended before its later figures.

    True when the side that holds fewer file names is known not to have
    passed and its names are the first of the other side's, in order. Both
    runners number an example's figures as it saves them, so such a side saved
    the same figures under the same names until it stopped.
    """
    if len(held_matlab) == len(held_python):
        return False

    # The side that holds fewer names, the other side's names, and how the shorter side's run ended
    if len(held_matlab) < len(held_python):
        fewer, more, ended = held_matlab, held_python, ended_matlab
    else:
        fewer, more, ended = held_python, held_matlab, ended_python
    return ended not in (PASSED, UNKNOWN) and fewer == more[: len(fewer)]


def without_explained_notes(pairing: Pairing, matlab_status: dict[str, str], python_status: dict[str, str]) -> Pairing:
    """The pairing with no note on the pairs of an example whose shorter side stopped early."""
    # The examples whose difference an early stop explains
    explained = {
        example
        for example, (held_matlab, held_python) in pairing.differing.items()
        if stopped_early(
            held_matlab, held_python, matlab_status.get(example, UNKNOWN), python_status.get(example, UNKNOWN)
        )
    }

    # Their pairs are the same figures, so they lose the warning; every other pair keeps what it had
    pairs = [replace(pair, note='') if example_of(pair.name) in explained else pair for pair in pairing.pairs]
    return replace(pairing, pairs=pairs)


def report(root: Path, pairing: Pairing, failing: list[str], excused: list[str]) -> None:
    """Print what a root's two folders hold, and the check's two groups."""
    # The summary line
    print(
        f'{root}: {len(pairing.pairs)} pairs; {len(pairing.matlab_only)} file names only MATLAB holds; '
        f'{len(pairing.python_only)} only Python holds; {len(pairing.differing)} examples whose sides differ'
    )

    # The check: the examples that fail it, then those a side did not pass
    for heading, lines in (
        ('CHECK FAILED: passed on both sides, or status not known, and the sides hold different figures', failing),
        ('a side did not pass, so its figures may be missing', excused),
    ):
        if lines:
            print(f'  {heading} ({len(lines)}):')
            for line in lines:
                print(f'    {line}')
    if not failing:
        print('  CHECK PASSED: every example that passed on both sides holds the same figures on both')


def compare_root(
    root: Path, out: Path | None, only: str | None, plan: bool, footnotes: dict[str, tuple[str, ...]] | None = None
) -> int:
    """Pair one root's figures, run the check, and compose unless planning; the root's exit status.

    footnotes gives, by capture key, what each pair of that example says under its figures.
    """
    # Refuse a root that lacks either figure folder, or holds two figures of one name
    matlab_folder = root / MATLAB_FOLDER
    python_folder = root / PYTHON_FOLDER
    for folder in (matlab_folder, python_folder):
        if not folder.is_dir():
            print(f'REFUSING {root}: {folder} is not a directory, so there is nothing to pair.', file=sys.stderr)
            return EXIT_REFUSED
    try:
        pairing = pair_figures(matlab_folder, python_folder, footnotes)
    except ValueError as duplicate:
        print(f'REFUSING {root}: {duplicate}. A pair is made by file name.', file=sys.stderr)
        return EXIT_REFUSED
    except OSError as unreadable:
        print(f'REFUSING {root}: a figure folder cannot be read: {unreadable}.', file=sys.stderr)
        return EXIT_REFUSED

    # Refuse a target inside a figure folder, where a composite would replace or join the figures read
    target_folder = out if out is not None else root / COMPOSITE_FOLDER
    for folder in (matlab_folder, python_folder):
        if target_folder.resolve().is_relative_to(folder.resolve()):
            print(f'REFUSING {root}: {target_folder} is inside {folder}, whose figures are read.', file=sys.stderr)
            return EXIT_REFUSED

    # The check, on each side's status where the root has its runtime table
    try:
        matlab_status = statuses_by_example(root / MATLAB_TABLE)
        python_status = statuses_by_example(root / PYTHON_TABLE)
    except (OSError, ValueError) as unreadable:
        print(f'REFUSING {root}: {unreadable}.', file=sys.stderr)
        return EXIT_REFUSED
    for table, statuses in ((MATLAB_TABLE, matlab_status), (PYTHON_TABLE, python_status)):
        if not statuses:
            print(f'{root / table} is absent or empty: no status is known for that side')
    failing, excused = check(pairing, matlab_status, python_status)
    report(root, pairing, failing, excused)
    status = EXIT_CHECK_FAILED if failing else 0

    # A side that stopped early saved the same figures until it stopped, so its pairs carry no warning
    pairing = without_explained_notes(pairing, matlab_status, python_status)

    # Narrow the pairs to the pattern, and stop here when only planning
    chosen = [pair for pair in pairing.pairs if only is None or fnmatch.fnmatchcase(pair.name, only)]
    if only is not None:
        print(f'  --only {only}: {len(chosen)} of the {len(pairing.pairs)} pairs')
    if plan:
        print(f'  planned only: nothing written into {target_folder}')
        return status

    # Compose each chosen pair, and keep the failures for the end
    try:
        target_folder.mkdir(parents=True, exist_ok=True)
    except OSError as unwritable:
        print(f'REFUSING {root}: {target_folder} cannot be made: {unwritable}.', file=sys.stderr)
        return EXIT_REFUSED
    failed = []
    for pair in chosen:
        # The PNG reader raises SyntaxError for a file that is not a PNG; a text renderer may raise RuntimeError
        try:
            compose(pair, target_folder / pair.name)
        except (OSError, ValueError, SyntaxError, RuntimeError) as problem:
            failed.append(f'{pair.name}: {type(problem).__name__}: {problem}')
    print(f'  wrote {len(chosen) - len(failed)} composites into {target_folder}')

    # A composite whose pair is gone is an earlier run's, and is the reader's to remove
    paired = {pair.name for pair in pairing.pairs}
    stale = sorted(path.name for path in target_folder.glob('*.png') if path.name not in paired)
    if stale:
        print(f'  {len(stale)} composites in {target_folder} have no pair now, and were left as they are:')
        for name in stale:
            print(f'    {name}')

    # Name each pair that failed; one failure makes the status 2
    for line in failed:
        print(f'FAILED {line}', file=sys.stderr)
    return EXIT_REFUSED if failed else status


def main(arguments: list[str] | None = None) -> int:
    """Read the command line and compare each root; the exit status."""
    # Read the command line, and refuse --out with more than one root
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='*', default=['Validation'], metavar='ROOT', help='an output root of a run')
    parser.add_argument('--plan', action='store_true', help='print the pairing and the check, and write nothing')
    parser.add_argument('--only', metavar='PATTERN', help='compose only the file names this shell pattern matches')
    parser.add_argument('--out', metavar='DIR', help='write the composites here; takes one ROOT only')
    options = parser.parse_args(arguments)
    if options.out is not None and len(options.roots) != 1:
        parser.error('--out takes one ROOT only: two roots hold figures of the same names')

    # The notes that explain a difference, read once; a list that cannot be read refuses every root
    try:
        footnotes = read_footnotes()
    except OSError as unreadable:
        print(f'REFUSING every root: a list of examples that differ without a defect: {unreadable}.', file=sys.stderr)
        return EXIT_REFUSED

    # Compare each root; the worst of their statuses is the exit status
    out = Path(options.out) if options.out is not None else None
    return max(compare_root(Path(root), out, options.only, options.plan, footnotes) for root in options.roots)


if __name__ == '__main__':
    raise SystemExit(main())
