"""The side-by-side composites of the figures both sides saved, and the check that none lacks a partner.

Not a port test: `scripts/compare_figures.py` has no MATLAB counterpart. It
reads the two folders a capture run saves its figures into, writes one
composite for each file name both hold, and checks that every example that
passed on both sides holds the same figures on both.

What a reader of the composites relies on, and what these tests hold it to:

* a pair is made by file name alone, through the subfolders the Python runner
  uses;
* two files of one name on one side refuse the root, because one of them
  would otherwise be dropped without a word;
* an example whose sides hold different file names is marked on each of its
  composites, since its numbering may not line up;
* such an example fails the check unless a side is known not to have passed,
  and the exit status says which happened;
* neither figure is resampled: every pixel of each side is in the composite,
  byte for byte, MATLAB's on the left, and a transparent pixel shows white,
  whatever the reader's own matplotlib settings;
* `--plan` writes nothing, no figure that is read is ever overwritten, and an
  earlier run's composite is never removed;
* a runtime table's row is read by the example's capture key, its roster path
  with '/' as '__' and no extension, which is what the runners name a figure
  by, so two examples of one file name in different folders are two examples;
* the composites of an example the corpus lists as drawing random numbers, or
  as an optimisation whose result is not reproducible, say so in blue under
  the figures, and a list that cannot be read refuses every root.

Every figure here is a small array written by the test, so nothing depends on
a capture run having been made. The MATLAB side's files are written with three
channels and the Python side's with four, as the two runners write them. The
script comes from SCRIPTS_UNDER_TEST (the repository by default), so that a
run against an older copy points there.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.image import imread, imsave
from PIL import Image

from _paths import ROOT

#: Where the script under test comes from: the repository, or an older copy.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

sys.path.insert(0, str(SOURCE / 'scripts'))

import compare_figures  # noqa: E402


def write_figure(path: Path, height: int, width: int, seed: int, channels: int = 3) -> np.ndarray:
    """Write an opaque PNG of pixels no layout would produce by chance, and return its colour bytes.

    Three channels give the file the MATLAB runner writes, and four the Python runner's.
    """
    pixels = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    if channels == 3:
        Image.fromarray(pixels).save(path)
    else:
        imsave(path, pixels)
    assert imread(path).shape[2] == channels
    return pixels


def read_colour_bytes(path: Path) -> np.ndarray:
    """A PNG's red, green and blue channels as bytes."""
    return np.rint(imread(path)[:, :, :3] * 255).astype(np.uint8)


def window_positions(canvas: np.ndarray, window: np.ndarray) -> list[tuple[int, int]]:
    """Every row and column at which a window sits in a canvas, byte for byte."""
    height, width = window.shape[:2]
    return [
        (top, left)
        for top in range(canvas.shape[0] - height + 1)
        for left in range(canvas.shape[1] - width + 1)
        if np.array_equal(canvas[top, left], window[0, 0])
        and np.array_equal(canvas[top : top + height, left : left + width], window)
    ]


def write_tables(root: Path, matlab: dict[str, str], python: dict[str, str]) -> None:
    """Write the two runtime tables of a root, with the two columns the check reads."""
    for table, statuses in ((compare_figures.MATLAB_TABLE, matlab), (compare_figures.PYTHON_TABLE, python)):
        lines = ['example\tstatus', *(f'{example}\t{status}' for example, status in statuses.items())]
        (root / table).write_text('\n'.join(lines) + '\n')


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """An output root with one pair in a subfolder, one plain pair, and one figure only each side holds."""
    write_figure(tmp_path / 'matlab-plots' / 'slosh_test_1_fig001.png', 30, 40, seed=1)
    write_figure(tmp_path / 'python-plots' / 'slosh_test' / 'slosh_test_1_fig001.png', 32, 44, seed=2, channels=4)
    write_figure(tmp_path / 'matlab-plots' / 'cosy_fig001.png', 30, 40, seed=3)
    write_figure(tmp_path / 'python-plots' / 'cosy_fig001.png', 30, 40, seed=4, channels=4)
    write_figure(tmp_path / 'matlab-plots' / 'matlab_alone_fig001.png', 30, 40, seed=5)
    write_figure(tmp_path / 'python-plots' / 'python_alone_fig001.png', 30, 40, seed=6, channels=4)
    return tmp_path


@pytest.fixture
def matched_root(tmp_path: Path) -> Path:
    """An output root whose two sides hold the same two file names, and no runtime table."""
    write_figure(tmp_path / 'matlab-plots' / 'cosy_fig001.png', 30, 40, seed=1)
    write_figure(tmp_path / 'python-plots' / 'cosy_fig001.png', 30, 40, seed=2, channels=4)
    write_figure(tmp_path / 'matlab-plots' / 'slosh_test_1_fig001.png', 30, 40, seed=3)
    write_figure(tmp_path / 'python-plots' / 'slosh_test' / 'slosh_test_1_fig001.png', 30, 40, seed=4, channels=4)
    return tmp_path


def test_a_pair_is_made_by_file_name_through_the_subfolders(root: Path) -> None:
    """The Python runner's subfolder does not hide a figure from its partner."""
    pairing = compare_figures.pair_figures(root / 'matlab-plots', root / 'python-plots')
    assert [pair.name for pair in pairing.pairs] == ['cosy_fig001.png', 'slosh_test_1_fig001.png']
    assert pairing.pairs[1].matlab == root / 'matlab-plots' / 'slosh_test_1_fig001.png'
    assert pairing.pairs[1].python == root / 'python-plots' / 'slosh_test' / 'slosh_test_1_fig001.png'
    assert pairing.matlab_only == ['matlab_alone_fig001.png']
    assert pairing.python_only == ['python_alone_fig001.png']


def test_two_figures_of_one_name_refuse_the_root(root: Path, capsys: pytest.CaptureFixture) -> None:
    """A second file of a paired name, in another subfolder, stops the root before anything is written."""
    write_figure(root / 'python-plots' / 'elsewhere' / 'cosy_fig001.png', 30, 40, seed=7)
    with pytest.raises(ValueError, match=r'two figures are named cosy_fig001\.png'):
        compare_figures.pair_figures(root / 'matlab-plots', root / 'python-plots')
    assert compare_figures.main([str(root)]) == 2
    assert 'REFUSING' in capsys.readouterr().err
    assert not (root / 'figureComparison').exists()


def test_a_root_without_one_of_the_two_folders_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A root with no MATLAB figure folder is an error, not zero pairs."""
    write_figure(tmp_path / 'python-plots' / 'cosy_fig001.png', 30, 40, seed=1)
    assert compare_figures.main([str(tmp_path)]) == 2
    assert 'matlab-plots is not a directory' in capsys.readouterr().err


def test_sides_that_differ_are_marked_on_that_example_only(root: Path) -> None:
    """Python saved a second figure of one example: both sides' first figures pair, with the note."""
    write_figure(root / 'python-plots' / 'cosy_fig002.png', 30, 40, seed=8)
    pairing = compare_figures.pair_figures(root / 'matlab-plots', root / 'python-plots')
    assert pairing.differing['cosy'] == (['cosy_fig001.png'], ['cosy_fig001.png', 'cosy_fig002.png'])
    assert 'slosh_test_1' not in pairing.differing
    notes = {pair.name: pair.note for pair in pairing.pairs}
    assert 'figures saved of this example: MATLAB 1, Python 2' in notes['cosy_fig001.png']
    assert notes['slosh_test_1_fig001.png'] == ''


def test_the_check_passes_when_both_sides_hold_the_same_names(
    matched_root: Path, capsys: pytest.CaptureFixture
) -> None:
    """No table is needed to pass: there is no difference to explain."""
    assert compare_figures.main([str(matched_root)]) == 0
    printed = capsys.readouterr().out
    assert 'CHECK PASSED' in printed
    assert 'matlab_runtimes.tsv is absent or empty' in printed
    composites = sorted(path.name for path in (matched_root / 'figureComparison').iterdir())
    assert composites == ['cosy_fig001.png', 'slosh_test_1_fig001.png']


def test_a_difference_fails_the_check_when_both_sides_passed(root: Path, capsys: pytest.CaptureFixture) -> None:
    """A figure only one side saved, of an example that passed on both, is the fault the check is for."""
    passed = {
        'cosy.py': 'PASS',
        'slosh_test_1.py': 'PASS',
        'matlab_alone.py': 'PASS',
        'python_alone.py': 'PASS',
    }
    write_tables(root, passed, passed)
    assert compare_figures.main([str(root)]) == 1
    printed = capsys.readouterr().out
    assert 'CHECK FAILED' in printed and 'CHECK PASSED' not in printed
    assert 'matlab_alone  MATLAB 1 (PASS)  Python 0 (PASS)' in printed
    assert 'python_alone  MATLAB 0 (PASS)  Python 1 (PASS)' in printed

    # The pairs are composed all the same
    composites = sorted(path.name for path in (root / 'figureComparison').iterdir())
    assert composites == ['cosy_fig001.png', 'slosh_test_1_fig001.png']


@pytest.mark.parametrize('ended', ['FAIL', 'TIMEOUT', 'CAPPED', 'NOPAIR'])
def test_a_side_that_did_not_pass_explains_its_missing_figures(
    root: Path, capsys: pytest.CaptureFixture, ended: str
) -> None:
    """A side that ended any other way than a pass may have saved nothing, on either side: neither fails the check."""
    passed = {
        'cosy.py': 'PASS',
        'slosh_test_1.py': 'PASS',
        'matlab_alone.py': 'PASS',
        'python_alone.py': 'PASS',
    }
    write_tables(root, {**passed, 'python_alone.py': ended}, {**passed, 'matlab_alone.py': ended})
    assert compare_figures.main([str(root), '--plan']) == 0
    printed = capsys.readouterr().out
    assert 'CHECK PASSED' in printed
    assert 'a side did not pass, so its figures may be missing (2)' in printed
    assert f'matlab_alone  MATLAB 1 (PASS)  Python 0 ({ended})' in printed


@pytest.fixture
def early_stop_root(tmp_path: Path) -> Path:
    """An output root where MATLAB holds the first two of one example's three figures, and Python all three."""
    for number in (1, 2):
        write_figure(tmp_path / 'matlab-plots' / f'cosy_fig00{number}.png', 30, 40, seed=number)
    for number in (1, 2, 3):
        write_figure(tmp_path / 'python-plots' / f'cosy_fig00{number}.png', 30, 40, seed=10 + number, channels=4)
    return tmp_path


def composite_has_the_warning(path: Path) -> bool:
    """Whether a composite of two 30-row figures is a note's band taller, with red in that band."""
    composite = read_colour_bytes(path).astype(int)
    plain_height = compare_figures.TITLE_HEIGHT + compare_figures.CAPTION_HEIGHT + 30 + compare_figures.MARGIN
    title, note_band = compare_figures.TITLE_HEIGHT, compare_figures.NOTE_HEIGHT
    band = composite[title : title + note_band]
    red = int(np.sum((band[:, :, 0] > 200) & (band[:, :, 1] < 80) & (band[:, :, 2] < 80)))
    assert composite.shape[0] in (plain_height, plain_height + note_band)
    assert (composite.shape[0] == plain_height + note_band) == (red > 0)
    return red > 0


@pytest.mark.parametrize('ended', ['FAIL', 'TIMEOUT', 'CAPPED'])
def test_a_side_that_stopped_early_pairs_its_figures_without_the_warning(early_stop_root: Path, ended: str) -> None:
    """MATLAB ended early holding the first two of Python's three names: its two pairs are the same figures."""
    write_tables(early_stop_root, {'cosy.py': ended}, {'cosy.py': 'PASS'})
    assert compare_figures.main([str(early_stop_root)]) == 0
    composites = sorted((early_stop_root / 'figureComparison').iterdir())
    assert [path.name for path in composites] == ['cosy_fig001.png', 'cosy_fig002.png']
    assert not any(composite_has_the_warning(path) for path in composites)


@pytest.mark.parametrize(
    ('matlab_ended', 'python_ended', 'exit_status'),
    [('PASS', 'PASS', 1), ('PASS', 'FAIL', 0), ('-', 'PASS', 1)],
)
def test_the_warning_stays_unless_the_shorter_side_is_known_to_have_stopped(
    early_stop_root: Path, matlab_ended: str, python_ended: str, exit_status: int
) -> None:
    """A shorter side that passed, or whose status is not known, lost a figure somewhere: the numbering may be off."""
    write_tables(early_stop_root, {'cosy.py': matlab_ended}, {'cosy.py': python_ended})
    assert compare_figures.main([str(early_stop_root)]) == exit_status
    composites = sorted((early_stop_root / 'figureComparison').iterdir())
    assert len(composites) == 2
    assert all(composite_has_the_warning(path) for path in composites)


def test_the_warning_stays_when_the_shorter_sides_names_are_not_the_first_of_the_others(tmp_path: Path) -> None:
    """MATLAB failed holding only the second of Python's two names, so its figure may not be Python's second."""
    write_figure(tmp_path / 'matlab-plots' / 'cosy_fig002.png', 30, 40, seed=1)
    for number in (1, 2):
        write_figure(tmp_path / 'python-plots' / f'cosy_fig00{number}.png', 30, 40, seed=10 + number, channels=4)
    write_tables(tmp_path, {'cosy.py': 'FAIL'}, {'cosy.py': 'PASS'})
    assert compare_figures.main([str(tmp_path)]) == 0
    assert composite_has_the_warning(tmp_path / 'figureComparison' / 'cosy_fig002.png')


def test_stopped_early_reads_the_side_that_holds_fewer_names() -> None:
    """Either side may be the one that stopped; the longer side's own ending explains nothing."""
    assert compare_figures.stopped_early(['a_fig001.png'], ['a_fig001.png', 'a_fig002.png'], 'FAIL', 'PASS')
    assert compare_figures.stopped_early(['a_fig001.png', 'a_fig002.png'], ['a_fig001.png'], 'PASS', 'TIMEOUT')
    assert not compare_figures.stopped_early(['a_fig001.png', 'a_fig002.png'], ['a_fig001.png'], 'FAIL', 'PASS')
    assert not compare_figures.stopped_early(['a_fig001.png'], ['a_fig001.png'], 'FAIL', 'FAIL')


def test_an_example_only_one_table_names_fails_the_check(root: Path, capsys: pytest.CaptureFixture) -> None:
    """A pass on one side and no row on the other explains nothing, so the difference is not excused."""
    passed = {'cosy.py': 'PASS', 'slosh_test_1.py': 'PASS'}
    write_tables(root, {**passed, 'matlab_alone.py': 'FAIL'}, {**passed, 'python_alone.py': 'PASS'})
    assert compare_figures.main([str(root), '--plan']) == 1
    printed = capsys.readouterr().out
    assert 'python_alone  MATLAB 0 (-)  Python 1 (PASS)' in printed
    assert 'matlab_alone  MATLAB 1 (FAIL)  Python 0 (-)' in printed
    assert 'a side did not pass, so its figures may be missing (1)' in printed


def test_an_example_no_table_names_fails_the_check(root: Path, capsys: pytest.CaptureFixture) -> None:
    """A figure of an example without a row is not explained by anything, so it is not excused."""
    passed = {'cosy.py': 'PASS', 'slosh_test_1.py': 'PASS', 'matlab_alone.py': 'PASS'}
    timed_out = {**passed, 'matlab_alone.py': 'TIMEOUT'}
    write_tables(root, passed, timed_out)
    assert compare_figures.main([str(root), '--plan']) == 1
    assert 'python_alone  MATLAB 0 (-)  Python 1 (-)' in capsys.readouterr().out


def test_two_examples_of_one_file_name_in_different_folders_are_two_examples(tmp_path: Path) -> None:
    """Each row is read by its capture key, so rows of one file name in two folders keep their own statuses."""
    table = tmp_path / compare_figures.PYTHON_TABLE
    table.write_text(
        'example\tstatus\nfitting/nmr_kinetics/glucose_exsy_a.py\tPASS\nkinetics/glucose_exsy_a.py\tFAIL\n'
        'kinetics/glucose_exsy_b.py\t-\n'
    )
    statuses = compare_figures.statuses_by_example(table)
    assert statuses == {
        'fitting__nmr_kinetics__glucose_exsy_a': 'PASS',
        'kinetics__glucose_exsy_a': 'FAIL',
        'kinetics__glucose_exsy_b': '-',
    }
    assert compare_figures.statuses_by_example(tmp_path / 'absent.tsv') == {}


def test_a_failure_of_one_example_does_not_excuse_another_of_its_file_name(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The example that failed is excused; the one of the same file name that passed and lost a figure is not."""
    write_figure(tmp_path / 'matlab-plots' / 'fitting__nmr_kinetics__glucose_exsy_a_fig001.png', 30, 40, seed=1)
    write_figure(tmp_path / 'matlab-plots' / 'kinetics__glucose_exsy_a_fig001.png', 30, 40, seed=2)
    write_figure(tmp_path / 'matlab-plots' / 'kinetics__glucose_exsy_a_fig002.png', 30, 40, seed=3)
    write_figure(tmp_path / 'python-plots' / 'kinetics__glucose_exsy_a_fig001.png', 30, 40, seed=4, channels=4)
    both = {'fitting/nmr_kinetics/glucose_exsy_a.py': 'PASS', 'kinetics/glucose_exsy_a.py': 'PASS'}
    write_tables(tmp_path, both, {**both, 'fitting/nmr_kinetics/glucose_exsy_a.py': 'FAIL'})
    assert compare_figures.main([str(tmp_path), '--plan']) == 1
    failing, excused = capsys.readouterr().out.split('a side did not pass')
    assert 'kinetics__glucose_exsy_a  MATLAB 2 (PASS)  Python 1 (PASS)' in failing
    assert 'fitting__nmr_kinetics__glucose_exsy_a  MATLAB 1 (PASS)  Python 0 (FAIL)' in excused


def test_a_table_without_the_columns_read_refuses_the_root(root: Path, capsys: pytest.CaptureFixture) -> None:
    """A table with one of the two columns missing is not read as a table of no rows, nor is a row cut short."""
    (root / compare_figures.MATLAB_TABLE).write_text('example\tverdict\na/cosy.py\tPASS\n')
    assert compare_figures.main([str(root), '--plan']) == 2
    assert 'has no `example` and `status` columns' in capsys.readouterr().err
    (root / compare_figures.MATLAB_TABLE).write_text('example\tstatus\na/cosy.py\n')
    assert compare_figures.main([str(root), '--plan']) == 2
    assert 'has a row that is cut short' in capsys.readouterr().err


@pytest.mark.parametrize(('matlab_rows', 'with_note'), [(30, False), (30, True), (150, False)])
def test_neither_figure_is_resampled(tmp_path: Path, matlab_rows: int, with_note: bool) -> None:
    """Each side's bytes are in the composite once, MATLAB's left of Python's, under the header."""
    # Compose two figures of different sizes; 150 rows give a canvas height that is not exact in inches
    matlab_pixels = write_figure(tmp_path / 'matlab.png', matlab_rows, 40, seed=1)
    python_pixels = write_figure(tmp_path / 'python.png', 52, 36, seed=2, channels=4)
    note = 'a note' if with_note else ''
    pair = compare_figures.Pair('cosy_fig001.png', tmp_path / 'matlab.png', tmp_path / 'python.png', note)
    compare_figures.compose(pair, tmp_path / 'composite.png')
    assert np.all(compare_figures.read_pixels(tmp_path / 'matlab.png')[:, :, 3] == 255)

    # The canvas is the header, the taller figure and the margin, and each figure sits in it once, under the header
    canvas = read_colour_bytes(tmp_path / 'composite.png')
    header_height = compare_figures.TITLE_HEIGHT + compare_figures.CAPTION_HEIGHT
    header_height += compare_figures.NOTE_HEIGHT if with_note else 0
    assert canvas.shape[0] == header_height + max(matlab_rows, 52) + compare_figures.MARGIN
    assert canvas.shape[1] == 3 * compare_figures.MARGIN + 2 * compare_figures.MINIMUM_PANEL_WIDTH
    ((matlab_top, matlab_left),) = window_positions(canvas, matlab_pixels)
    ((python_top, python_left),) = window_positions(canvas, python_pixels)
    assert matlab_top == python_top == header_height
    assert matlab_left == compare_figures.MARGIN + (compare_figures.MINIMUM_PANEL_WIDTH - 40) // 2
    assert matlab_left + 40 <= python_left
    assert not (tmp_path / 'composite.png.part').exists()


def test_the_note_is_drawn_in_red_under_the_title(tmp_path: Path) -> None:
    """The band between title and captions holds red pixels with a note, and the header none without."""
    write_figure(tmp_path / 'matlab.png', 30, 40, seed=1)
    write_figure(tmp_path / 'python.png', 30, 40, seed=2, channels=4)

    def red_pixels(note: str, rows: slice) -> int:
        """How many clearly red pixels the composite's given rows hold."""
        pair = compare_figures.Pair('cosy_fig001.png', tmp_path / 'matlab.png', tmp_path / 'python.png', note)
        compare_figures.compose(pair, tmp_path / 'composite.png')
        band = read_colour_bytes(tmp_path / 'composite.png')[rows].astype(int)
        return int(np.sum((band[:, :, 0] > 200) & (band[:, :, 1] < 80) & (band[:, :, 2] < 80)))

    title, note_band = compare_figures.TITLE_HEIGHT, compare_figures.NOTE_HEIGHT
    assert red_pixels('these two may not be the same figure', slice(title, title + note_band)) > 0
    assert red_pixels('', slice(0, title + compare_figures.CAPTION_HEIGHT)) == 0


def test_matlab_is_the_left_panel(tmp_path: Path) -> None:
    """The panels run MATLAB then Python, each side's name with its own file."""
    pair = compare_figures.Pair('cosy_fig001.png', tmp_path / 'from_matlab.png', tmp_path / 'from_python.png', '')
    assert compare_figures.panels_of(pair) == [
        ('MATLAB', tmp_path / 'from_matlab.png'),
        ('Python', tmp_path / 'from_python.png'),
    ]


def test_a_caption_gives_width_then_height_and_the_files_own_date(tmp_path: Path) -> None:
    """The size is read from the pixels, width first, and the date from the file."""
    write_figure(tmp_path / 'wide.png', 30, 40, seed=1)
    os.utime(tmp_path / 'wide.png', (1_700_000_000, 1_700_000_000))
    pixels = compare_figures.read_pixels(tmp_path / 'wide.png')
    saved = compare_figures.datetime.fromtimestamp(1_700_000_000).strftime('%Y-%m-%d %H:%M')
    assert (
        compare_figures.caption_of('MATLAB', tmp_path / 'wide.png', pixels)
        == f'MATLAB  |  40 x 30 px  |  saved {saved}'
    )


def test_a_transparent_pixel_shows_white(tmp_path: Path) -> None:
    """A figure saved with a clear background is read against white, and its one opaque pixel is where it belongs."""
    clear = np.zeros((30, 40, 4), dtype=np.uint8)
    clear[7, 11] = (10, 200, 30, 255)
    imsave(tmp_path / 'clear.png', clear)
    write_figure(tmp_path / 'opaque.png', 30, 40, seed=1, channels=4)
    pair = compare_figures.Pair('cosy_fig001.png', tmp_path / 'clear.png', tmp_path / 'opaque.png', '')
    compare_figures.compose(pair, tmp_path / 'composite.png')

    canvas = read_colour_bytes(tmp_path / 'composite.png')
    top = compare_figures.TITLE_HEIGHT + compare_figures.CAPTION_HEIGHT
    left = compare_figures.MARGIN + (compare_figures.MINIMUM_PANEL_WIDTH - 40) // 2
    region = canvas[top : top + 30, left : left + 40].copy()
    assert tuple(region[7, 11]) == (10, 200, 30)
    region[7, 11] = 255
    assert np.all(region == 255)


def test_a_greyscale_figure_is_read_into_all_three_channels(tmp_path: Path) -> None:
    """A PNG with no colour axis keeps its bytes in each colour channel, and is opaque."""
    grey = np.random.default_rng(3).integers(0, 256, size=(30, 40), dtype=np.uint8)
    Image.fromarray(grey).save(tmp_path / 'grey.png')
    assert imread(tmp_path / 'grey.png').ndim == 2
    pixels = compare_figures.read_pixels(tmp_path / 'grey.png')
    assert pixels.shape == (30, 40, 4)
    assert all(np.array_equal(pixels[:, :, channel], grey) for channel in range(3))
    assert np.all(pixels[:, :, 3] == 255)


def test_the_readers_own_settings_do_not_change_the_composite(tmp_path: Path) -> None:
    """Settings that crop a saved figure or clear its background leave the composite's bytes as they were."""
    write_figure(tmp_path / 'matlab.png', 30, 40, seed=1)
    write_figure(tmp_path / 'python.png', 52, 36, seed=2, channels=4)
    pair = compare_figures.Pair('cosy_fig001.png', tmp_path / 'matlab.png', tmp_path / 'python.png', '')
    compare_figures.compose(pair, tmp_path / 'plain.png')
    settings = {'savefig.bbox': 'tight', 'savefig.transparent': True, 'image.interpolation': 'bicubic'}
    with matplotlib.rc_context(settings):
        compare_figures.compose(pair, tmp_path / 'under_settings.png')
    assert np.array_equal(imread(tmp_path / 'plain.png'), imread(tmp_path / 'under_settings.png'))


def test_plan_writes_nothing(matched_root: Path, capsys: pytest.CaptureFixture) -> None:
    """--plan prints the pairing and the check, and leaves the root as it was."""
    before = sorted(matched_root.rglob('*'))
    assert compare_figures.main([str(matched_root), '--plan']) == 0
    assert 'planned only' in capsys.readouterr().out
    assert sorted(matched_root.rglob('*')) == before


def test_only_composes_the_names_its_pattern_matches(matched_root: Path, capsys: pytest.CaptureFixture) -> None:
    """--only narrows what is written, --out says where, and a pair not chosen is not called stale."""
    out = matched_root / 'elsewhere'
    assert compare_figures.main([str(matched_root), '--out', str(out)]) == 0
    capsys.readouterr()

    # A composite the pattern does not match is left exactly as it was
    (out / 'slosh_test_1_fig001.png').unlink()
    (out / 'cosy_fig001.png').write_bytes(b'left as it was')
    assert compare_figures.main([str(matched_root), '--only', 'slosh_*', '--out', str(out)]) == 0
    assert sorted(path.name for path in out.iterdir()) == ['cosy_fig001.png', 'slosh_test_1_fig001.png']
    assert (out / 'cosy_fig001.png').read_bytes() == b'left as it was'
    printed = capsys.readouterr().out
    assert '--only slosh_*: 1 of the 2 pairs' in printed
    assert 'have no pair now' not in printed
    assert not (matched_root / 'figureComparison').exists()


def test_only_does_not_narrow_the_check(root: Path) -> None:
    """A pattern that matches no differing example still leaves the check failing on those that differ."""
    passed = {
        'cosy.py': 'PASS',
        'slosh_test_1.py': 'PASS',
        'matlab_alone.py': 'PASS',
        'python_alone.py': 'PASS',
    }
    write_tables(root, passed, passed)
    assert compare_figures.main([str(root), '--only', 'cosy_*']) == 1
    assert [path.name for path in (root / 'figureComparison').iterdir()] == ['cosy_fig001.png']


def test_the_worst_of_several_roots_is_the_exit_status(root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """A root that fails the check, or one that is refused, is not hidden by a root that passes beside it."""
    passing = tmp_path_factory.mktemp('passing')
    write_figure(passing / 'matlab-plots' / 'cosy_fig001.png', 30, 40, seed=1)
    write_figure(passing / 'python-plots' / 'cosy_fig001.png', 30, 40, seed=2, channels=4)
    without_folders = tmp_path_factory.mktemp('without_folders')
    assert compare_figures.main([str(passing), '--plan']) == 0
    assert compare_figures.main([str(passing), str(root), '--plan']) == 1
    assert compare_figures.main([str(root), str(passing), '--plan']) == 1
    assert compare_figures.main([str(root), str(without_folders), str(passing), '--plan']) == 2


def test_out_takes_one_root_only(matched_root: Path) -> None:
    """Two roots hold figures of the same names, so one folder cannot take both."""
    with pytest.raises(SystemExit) as refusal:
        compare_figures.main([str(matched_root), str(matched_root), '--out', str(matched_root / 'out')])
    assert refusal.value.code == 2


@pytest.mark.parametrize('inside', ['matlab-plots', 'python-plots/composites'])
def test_out_inside_a_figure_folder_is_refused(matched_root: Path, inside: str, capsys: pytest.CaptureFixture) -> None:
    """A composite written there would replace a figure that is read, or be read as one by the next run."""
    before = {path: path.read_bytes() for path in matched_root.rglob('*.png')}
    existed = (matched_root / inside).exists()
    assert compare_figures.main([str(matched_root), '--out', str(matched_root / inside)]) == 2
    assert 'whose figures are read' in capsys.readouterr().err
    assert (matched_root / inside).exists() == existed
    assert {path: path.read_bytes() for path in matched_root.rglob('*.png')} == before


def test_an_earlier_composite_without_a_pair_is_reported_and_left(
    matched_root: Path, capsys: pytest.CaptureFixture
) -> None:
    """A composite whose pair is gone stays where it is, and the run says so."""
    stale = write_figure(matched_root / 'figureComparison' / 'gone_fig001.png', 30, 40, seed=9)
    assert compare_figures.main([str(matched_root)]) == 0
    assert '1 composites' in capsys.readouterr().out
    assert np.array_equal(read_colour_bytes(matched_root / 'figureComparison' / 'gone_fig001.png'), stale)


def test_an_unreadable_figure_fails_its_pair_and_not_the_rest(
    matched_root: Path, capsys: pytest.CaptureFixture
) -> None:
    """A file that is no PNG is named on stderr, the exit is 2, and the other pair is still written."""
    (matched_root / 'python-plots' / 'cosy_fig001.png').write_bytes(b'not a PNG')
    assert compare_figures.main([str(matched_root)]) == 2
    assert 'FAILED cosy_fig001.png' in capsys.readouterr().err
    assert [path.name for path in (matched_root / 'figureComparison').iterdir()] == ['slosh_test_1_fig001.png']


def blue_pixels(path: Path, rows: slice) -> int:
    """How many clearly blue pixels the given rows of a composite hold."""
    band = read_colour_bytes(path)[rows].astype(int)
    return int(np.sum((band[:, :, 2] > 200) & (band[:, :, 0] < 80) & (band[:, :, 1] < 80)))


def test_the_corpus_lists_give_each_listed_example_its_note() -> None:
    """A random example and an unreproducible optimisation each get their own lines, by capture key."""
    footnotes = compare_figures.read_footnotes()
    (random_note,) = footnotes['fundamentals__correlation_function_1']
    assert 'different random draws' in random_note
    chaotic = ' '.join(footnotes['quantum_tech__circuit_qed__cavity_fock_grape_a'])
    assert 'flat optimum' in chaotic and 'one-ulp change to its guess' in chaotic
    assert (
        footnotes['quantum_tech__circuit_qed__cavity_fock_grape_b']
        == footnotes['quantum_tech__circuit_qed__cavity_fock_grape_a']
    )
    assert 'nmr_liquids__cosy90_rotenone' not in footnotes
    partly = ' '.join(footnotes['fundamentals__nuclear_structure__woods_saxon'])
    assert 'not reproducible' in partly and 'its other results are compared' in partly


def test_no_example_is_on_the_random_list_and_on_the_partly_random_list() -> None:
    """The first list takes an example out of the comparison and the third says it is compared, so none is on both."""

    def rows(name: str) -> set[str]:
        lines = (compare_figures.CORPUS / name).read_text().splitlines()
        return {line.strip() for line in lines if line.strip() and not line.startswith('#')}

    partly = rows('partly_nondeterministic_examples.txt')
    assert partly
    assert not partly & rows('nondeterministic_examples.txt')
    roster = {line.split('\t')[0] for line in (compare_figures.CORPUS / 'roster.txt').read_text().splitlines()}
    assert partly <= roster


def test_a_list_is_one_roster_path_a_line_with_comments_and_blank_lines_naming_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every row of each list is keyed as the runners key a figure, and an example in both lists gets both notes."""
    (tmp_path / 'random.txt').write_text('# a header\n\nfitting/cosy.py\n  kinetics/noesy.py  \n')
    (tmp_path / 'chaotic.txt').write_text('# a header\n# kinetics/hsqc.py\nkinetics/noesy.py\n')
    lists = ((tmp_path / 'random.txt', ('drawn at random',)), (tmp_path / 'chaotic.txt', ('one', 'two')))
    monkeypatch.setattr(compare_figures, 'FOOTNOTE_LISTS', lists)
    assert compare_figures.read_footnotes() == {
        'fitting__cosy': ('drawn at random',),
        'kinetics__noesy': ('drawn at random', 'one', 'two'),
    }


def test_a_list_that_cannot_be_read_refuses_every_root(
    matched_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A missing list is not read as a list of nothing, which would drop every note without a word."""
    monkeypatch.setattr(compare_figures, 'FOOTNOTE_LISTS', ((matched_root / 'absent.txt', ('note',)),))
    assert compare_figures.main([str(matched_root)]) == 2
    assert 'REFUSING every root' in capsys.readouterr().err
    assert not (matched_root / 'figureComparison').exists()


def test_a_listed_examples_composites_carry_its_note_in_blue_under_the_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The note is under both figures, the canvas grows by its lines, and an example no list names has none."""
    # Grey figures, so that no blue pixel can come from a figure
    for key in ('fundamentals__correlation_function_1', 'quantum_tech__circuit_qed__cavity_fock_grape_a', 'cosy'):
        for side, height, width in (('matlab-plots', 30, 40), ('python-plots', 52, 36)):
            (tmp_path / side).mkdir(exist_ok=True)
            Image.fromarray(np.full((height, width, 3), 128, dtype=np.uint8)).save(
                tmp_path / side / f'{key}_fig001.png'
            )
    assert compare_figures.main([str(tmp_path)]) == 0
    capsys.readouterr()

    # Under the figures and their margin: one line for random draws, two for the optimisation, none otherwise
    under_figures = compare_figures.TITLE_HEIGHT + compare_figures.CAPTION_HEIGHT + 52 + compare_figures.MARGIN
    for key, lines in (
        ('fundamentals__correlation_function_1', 1),
        ('quantum_tech__circuit_qed__cavity_fock_grape_a', 2),
        ('cosy', 0),
    ):
        composite = tmp_path / 'figureComparison' / f'{key}_fig001.png'
        assert read_colour_bytes(composite).shape[0] == under_figures + lines * compare_figures.FOOTNOTE_HEIGHT
        assert (blue_pixels(composite, slice(under_figures, None)) > 0) == (lines > 0)
        assert blue_pixels(composite, slice(0, under_figures)) == 0
