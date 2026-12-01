"""run_example.py saves every figure an example draws, shown or not.

THE FAILURE THIS PINS. A runner that saves figures only when the example calls
plt.show() leaves no PNG for a figure the example draws and never shows, while
the MATLAB runner, which saves every figure open when the example ends, leaves
one. The two sides' figure folders then disagree for every such example, and
nothing says so.

THE SECOND FAILURE. The runner named a figure by the example's file name
alone, so two examples of one file name in different folders, such as
kinetics/glucose_exsy_a and fitting/nmr_kinetics/glucose_exsy_a, wrote the
same files, and the second overwrote the first without a word. Nor did a run
remove the figures an earlier run of the example had left, so a figure the
example no longer draws stayed and was compared as though it were current.

THE CONTRACT. Every figure the example drew is saved as
``<capture key>_fig<NNN>.png``, numbered in the order it was saved: at each
plt.show(), and once more when the example ends, for the figures still open,
whether the example passed or failed. The capture key is the example's path
under src/spintropy/examples with '/' replaced by '__' and no extension, the
name its parity capture takes and the key compare_figures.py reads a runtime
table by; a file outside the corpus has none, and its figures carry its file
name. Before the example runs, the files ``<capture key>_fig<NNN>.png`` an
earlier run left in its folder are deleted, and no other file is. A figure is
saved once. plt.show(block=False), which plt.pause() calls on each frame,
saves nothing and leaves the figure open. ``COMPUTE_S`` stays the last line
of stdout.

Every example here is a stub the test writes, run by a private copy of the
runner taken from SCRIPTS_UNDER_TEST (the repository by default; a mutation
run points it at a mutated copy). A stub of the corpus is written under the
copy's own src/spintropy/examples.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from matplotlib.image import imread

from _paths import ROOT

#: Where the runner under test comes from: the repository, or a mutated copy.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

#: The fixed shape of run_example.py's last line.
LAST_LINE = re.compile(r'^COMPUTE_S [0-9]+\.[0-9]{3}$')

#: Draws one figure and ends without showing it.
NEVER_SHOWN = """import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
"""

#: Shows two figures, then draws a third and ends.
SHOWN_THEN_LEFT_OPEN = """import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
plt.figure()
plt.plot([0, 1], [1, 0])
plt.show()
plt.figure()
plt.plot([0, 1], [1, 1])
"""

#: Shows every figure it draws.
ALL_SHOWN = """import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
plt.show()
"""

#: Redraws one figure frame by frame, as a fit's progress plot does.
PAUSED_ON_EACH_FRAME = """import matplotlib.pyplot as plt

plt.figure()
for frame in range(3):
    plt.clf()
    plt.plot([0, 1], [0, frame])
    plt.pause(0.001)
"""

#: Draws a figure, then fails.
FAILS_AFTER_DRAWING = """import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
raise RuntimeError('the example failed after it drew')
"""

#: Draws nothing.
NO_FIGURE = """print('no figure')
"""

#: Leaves three figures open; the second cannot be drawn, because its title is not valid mathtext.
ONE_FIGURE_CANNOT_BE_DRAWN = r"""import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
plt.figure()
plt.title('$\\frac{$')
plt.figure()
plt.plot([0, 1], [1, 0])
"""

#: Leaves a wide figure and then a tall one open.
WIDE_THEN_TALL = """import matplotlib.pyplot as plt

plt.figure(figsize=(8, 2))
plt.plot([0, 1], [0, 1])
plt.figure(figsize=(2, 8))
plt.plot([0, 1], [0, 1])
"""

#: Draws a figure, then leaves through sys.exit() with a status of its own.
EXITS_AFTER_DRAWING = """import sys

import matplotlib.pyplot as plt

plt.figure()
plt.plot([0, 1], [0, 1])
sys.exit(3)
"""


@pytest.fixture(scope='module')
def runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A private copy of run_example.py."""
    tree = tmp_path_factory.mktemp('run_example_figures')
    (tree / 'scripts').mkdir()
    shutil.copy2(SOURCE / 'scripts' / 'run_example.py', tree / 'scripts' / 'run_example.py')
    return tree / 'scripts' / 'run_example.py'


def run_stub(
    runner: Path, tmp_path: Path, body: str, *extra: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run a stub example named stub.py; the finished process and the files it left in its plots directory, sorted."""
    (tmp_path / 'stub.py').write_text(body)
    environment = {name: value for name, value in os.environ.items() if name not in ('PYTHONPATH', 'SPINTROPY_CAPTURE')}
    finished = subprocess.run(
        [sys.executable, str(runner), str(tmp_path / 'stub.py'), '--plots-dir', str(tmp_path / 'plots'), *extra],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return finished, sorted(path.name for path in (tmp_path / 'plots').iterdir())


def test_a_figure_never_shown_is_saved_when_the_example_ends(runner: Path, tmp_path: Path) -> None:
    """The figure the MATLAB runner would save is saved here too."""
    finished, figures = run_stub(runner, tmp_path, NEVER_SHOWN)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png']
    assert LAST_LINE.match(finished.stdout.splitlines()[-1])


def test_the_numbering_runs_on_from_the_figures_already_shown(runner: Path, tmp_path: Path) -> None:
    """Two figures saved at plt.show() and one at the end are three files, none written twice."""
    finished, figures = run_stub(runner, tmp_path, SHOWN_THEN_LEFT_OPEN)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png', 'stub_fig002.png', 'stub_fig003.png']


def test_a_figure_already_shown_is_not_saved_again(runner: Path, tmp_path: Path) -> None:
    """plt.show() closes what it saved, so the end of the example finds nothing open."""
    finished, figures = run_stub(runner, tmp_path, ALL_SHOWN)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png']


def test_a_figure_redrawn_frame_by_frame_is_saved_once(runner: Path, tmp_path: Path) -> None:
    """plt.pause() saves no frame; the figure's last state is saved when the example ends."""
    finished, figures = run_stub(runner, tmp_path, PAUSED_ON_EACH_FRAME)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png']


def test_a_failed_example_keeps_the_figure_it_drew(runner: Path, tmp_path: Path) -> None:
    """The exit is still 1, and the partial figure is evidence of where the example got to."""
    finished, figures = run_stub(runner, tmp_path, FAILS_AFTER_DRAWING)
    assert finished.returncode == 1
    assert 'the example failed after it drew' in finished.stderr
    assert figures == ['stub_fig001.png']
    assert LAST_LINE.match(finished.stdout.splitlines()[-1])


def test_an_example_without_a_figure_saves_none(runner: Path, tmp_path: Path) -> None:
    """Nothing is written for an example that drew nothing."""
    finished, figures = run_stub(runner, tmp_path, NO_FIGURE)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == []


def test_a_figure_that_cannot_be_drawn_costs_only_itself(runner: Path, tmp_path: Path) -> None:
    """The run still passes and says so on stderr; the figures either side keep their numbers; no part file stays."""
    finished, figures = run_stub(runner, tmp_path, ONE_FIGURE_CANNOT_BE_DRAWN)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert 'could not save a figure of stub' in finished.stderr
    assert figures == ['stub_fig001.png', 'stub_fig003.png']
    assert LAST_LINE.match(finished.stdout.splitlines()[-1])


def test_figures_left_open_are_numbered_in_the_order_they_were_drawn(runner: Path, tmp_path: Path) -> None:
    """The first figure drawn is the first file, as on the MATLAB side: the comparison pairs by that number."""
    finished, figures = run_stub(runner, tmp_path, WIDE_THEN_TALL)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png', 'stub_fig002.png']
    first_rows, first_columns = imread(tmp_path / 'plots' / 'stub_fig001.png').shape[:2]
    second_rows, second_columns = imread(tmp_path / 'plots' / 'stub_fig002.png').shape[:2]
    assert first_columns > first_rows
    assert second_rows > second_columns


def test_an_example_that_calls_sys_exit_keeps_its_figure_and_its_status(runner: Path, tmp_path: Path) -> None:
    """The figure open when the example left is saved, and the exit status is the example's own."""
    finished, figures = run_stub(runner, tmp_path, EXITS_AFTER_DRAWING)
    assert finished.returncode == 3
    assert figures == ['stub_fig001.png']


def test_a_figure_saved_at_the_end_lands_in_the_plots_directory_not_the_workdir(runner: Path, tmp_path: Path) -> None:
    """Under --workdir the example runs elsewhere, and the figure still goes where the caller said."""
    finished, figures = run_stub(runner, tmp_path, NEVER_SHOWN, '--workdir', str(tmp_path / 'workdir'))
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png']
    assert 'WORKDIR_LEFT' not in finished.stdout
    assert list((tmp_path / 'workdir').iterdir()) == []


def corpus_tree(tmp_path: Path) -> Path:
    """A private copy of run_example.py and compare_figures.py in a tree of its own, with an empty corpus."""
    tree = tmp_path / 'tree'
    (tree / 'scripts').mkdir(parents=True)
    for script in ('run_example.py', 'compare_figures.py'):
        shutil.copy2(SOURCE / 'scripts' / script, tree / 'scripts' / script)
    (tree / 'src' / 'spintropy' / 'examples').mkdir(parents=True)
    return tree


def run_corpus_stub(tree: Path, roster_path: str, body: str, plots: Path) -> subprocess.CompletedProcess[str]:
    """Write a stub at its roster path under the tree's corpus, and run it with its figures going to plots."""
    example = tree / 'src' / 'spintropy' / 'examples' / roster_path
    example.parent.mkdir(parents=True, exist_ok=True)
    example.write_text(body)
    environment = {name: value for name, value in os.environ.items() if name not in ('PYTHONPATH', 'SPINTROPY_CAPTURE')}
    return subprocess.run(
        [sys.executable, str(tree / 'scripts' / 'run_example.py'), str(example), '--plots-dir', str(plots)],
        cwd=tree,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_two_examples_of_one_file_name_in_different_folders_keep_their_figures_apart(tmp_path: Path) -> None:
    """Each figure carries the example's capture key, so neither example's figure replaces the other's."""
    tree = corpus_tree(tmp_path)
    plots = tmp_path / 'plots'
    for roster_path in ('fitting/nmr_kinetics/glucose_exsy_a.py', 'kinetics/glucose_exsy_a.py'):
        finished = run_corpus_stub(tree, roster_path, NEVER_SHOWN, plots)
        assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
        assert 'no capture key' not in finished.stderr
    assert sorted(path.name for path in plots.iterdir()) == [
        'fitting__nmr_kinetics__glucose_exsy_a_fig001.png',
        'kinetics__glucose_exsy_a_fig001.png',
    ]


def test_the_figures_key_is_the_captures_and_the_one_compare_figures_reads(tmp_path: Path) -> None:
    """The figure's name, the parity capture's name and the comparison's key of the roster path are one key."""
    tree = corpus_tree(tmp_path)
    plots = tmp_path / 'plots'
    finished = run_corpus_stub(tree, 'kinetics/glucose_exsy_a.py', NEVER_SHOWN, plots)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    figures = [path.name for path in plots.iterdir()]

    # The capture's name, from the runner's own function, and the comparison's key, from its own
    example = tree / 'src' / 'spintropy' / 'examples' / 'kinetics' / 'glucose_exsy_a.py'
    names = subprocess.run(
        [
            sys.executable,
            '-c',
            'import sys; sys.path.insert(0, sys.argv[1]); import run_example, compare_figures; '
            'print(run_example.capture_destination(sys.argv[2], sys.argv[3])); '
            'print(compare_figures.capture_key_of(sys.argv[4]))',
            str(tree / 'scripts'),
            str(example),
            str(tmp_path / 'captures'),
            'kinetics/glucose_exsy_a.py',
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert names.returncode == 0, names.stderr[-1500:]
    capture, comparison_key = names.stdout.split()
    assert figures == [Path(capture).stem + '_fig001.png'] == [comparison_key + '_fig001.png']


def test_a_routed_example_keeps_its_subfolder_under_its_capture_key(tmp_path: Path) -> None:
    """The three families routed to subfolders still go there, named by the key."""
    tree = corpus_tree(tmp_path)
    plots = tmp_path / 'plots'
    finished = run_corpus_stub(tree, 'nmr_diffusion/slosh_test_1.py', NEVER_SHOWN, plots)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert [path.relative_to(plots).as_posix() for path in plots.rglob('*.png')] == [
        'slosh_test/nmr_diffusion__slosh_test_1_fig001.png'
    ]


def test_an_earlier_runs_figures_of_the_example_are_deleted_and_nothing_else(tmp_path: Path) -> None:
    """A figure the example no longer draws goes; another example's, and any other file, stay as they were."""
    tree = corpus_tree(tmp_path)
    plots = tmp_path / 'plots'
    plots.mkdir()
    older = ['kinetics__glucose_exsy_a_fig001.png', 'kinetics__glucose_exsy_a_fig002.png']
    kept = [
        'kinetics__glucose_exsy_a_figure.png',
        'kinetics__glucose_exsy_a_fig003.png.part',
        'kinetics__glucose_exsy_ab_fig001.png',
        'kinetics__glucose_exsy_b_fig001.png',
        'fitting__nmr_kinetics__glucose_exsy_a_fig002.png',
        'glucose_exsy_a_fig002.png',
        'notes.txt',
    ]
    for name in older + kept:
        (plots / name).write_bytes(b'left by an earlier run: ' + name.encode())
    (plots / 'kinetics__glucose_exsy_a_fig009.png').mkdir()

    # The example draws one figure: its first is written anew, its second is gone, and the directory stays
    finished = run_corpus_stub(tree, 'kinetics/glucose_exsy_a.py', NEVER_SHOWN, plots)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert sorted(path.name for path in plots.iterdir()) == sorted(
        ['kinetics__glucose_exsy_a_fig001.png', 'kinetics__glucose_exsy_a_fig009.png', *kept]
    )
    assert imread(plots / 'kinetics__glucose_exsy_a_fig001.png').ndim == 3
    assert all((plots / name).read_bytes() == b'left by an earlier run: ' + name.encode() for name in kept)


def test_an_earlier_runs_figures_go_even_when_the_example_draws_none(tmp_path: Path) -> None:
    """The deletion comes before the example runs, so a figure it stopped drawing is not left to be compared."""
    tree = corpus_tree(tmp_path)
    plots = tmp_path / 'plots'
    plots.mkdir()
    (plots / 'kinetics__glucose_exsy_a_fig001.png').write_bytes(b'left by an earlier run')
    finished = run_corpus_stub(tree, 'kinetics/glucose_exsy_a.py', NO_FIGURE, plots)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert list(plots.iterdir()) == []


def test_a_file_outside_the_corpus_is_named_by_its_file_name_and_says_so(runner: Path, tmp_path: Path) -> None:
    """It has no capture key; its figure carries its file name, and stderr gives the reason."""
    finished, figures = run_stub(runner, tmp_path, NEVER_SHOWN)
    assert finished.returncode == 0, finished.stdout[-1500:] + finished.stderr[-1500:]
    assert figures == ['stub_fig001.png']
    assert 'so it has no capture key, and its figures are named by its file name, stub' in finished.stderr
