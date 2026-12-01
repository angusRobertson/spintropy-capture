"""run_example.m redraws a figure that MATLAB's renderer left blank from MATLAB's vector export, when it fits.

THE FAILURE THIS PINS. MATLAB R2025b draws every figure through WebGL, which on a node without graphics
hardware runs in software. exportgraphics renders the figure again at the export resolution, and a figure
the renderer does not finish is written as a blank PNG, black inside a white margin, or as a garbled or
partly drawn one. The runner wrote such PNGs as the figures' captures and said nothing. A redraw from the
vector export with no bound on its memory then ended a passing run at the run's memory limit, which the
sweep reads as CAPPED and publishes no capture for, and it named its files with tempname() alone, which is
the system's temporary folder whenever TMPDIR is unset. The folder that replaced it was made under the
repository's tmp/ even inside a job, so a run killed there would have left it in the repository; and an
error in the throwaway export or in reading a PNG back would have escaped before the run printed its verdict.
A redraw of every export slower than a time limit, blank or not, then replaced MATLAB's own drawing of a
complete figure with the vector pipeline's, whose strokes, colours and glyphs differ from it.

THE CONTRACT. save_open_figures makes a folder of the run's own for its intermediate files: inside a SLURM
job, in the folder TMPDIR names when that is an absolute path outside /tmp and /var/tmp, and otherwise under
the repository's tmp/; and it removes the folder when it returns. Before the first figure it exports a
hidden throwaway figure into that folder, which waits for what the renderer is still drawing, and closes
it. It then exports each PNG exactly as before, with exportgraphics at 150 dpi and saveas when exportgraphics
errors, timing that export alone, and reads the PNG back. A PNG of fewer than 16 colours is drawn again from
the figure's SVG export with vector content, by rsvg-convert at 150 dpi on a white background. Any other PNG
is kept as the export wrote it, however long the export took: no time limit decides anything. The redraw is
not tried when the figure has transparency (a face, edge or marker alpha other than 1), when the memory left
to the run cannot be read, or when the memory its points may need, bytes_per_point each, is more than the
run has left: the least room under the memory.max of each cgroup above the process, and the system's
MemAvailable. Nor is the SVG used when it embeds a raster with at least a quarter of the PNG's pixels, nor
the PNG drawn from it when that is blank too. When the redraw is not used, the blank PNG the export wrote is
kept, and stderr says so; either note gives the seconds the export took and the seconds the redraw took. The
throwaway export and the read-back are each guarded: an error in either is noted on stderr, and the figures
are exported all the same.

THE NAMES. The runner named a figure by the example's file name alone, so two examples of one file name in
different folders wrote the same files, and an earlier run's figures stayed beside a new run's. A figure is
now named <capture key>_fig<NNN>.png, the key coming from capture_key, the one derivation capture_destination
uses too: the example's path under its examples root with '/' as '__' and no extension. A file under no root
has no key and carries its file name, which stderr notes. Before the example runs, the files
<capture key>_fig<NNN>.png in the plots folder are deleted, and nothing else is.

MATLAB does not run here. The structure is read from the source; the command line, the quoting it builds
and the patterns that find an embedded raster, the process's cgroup and the available memory are run for
real, through the shell, rsvg-convert and the regular expression engine, on this machine's own files. The
runner comes from SCRIPTS_UNDER_TEST (the repository by default), so that a run against an older copy
points there.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from matplotlib.image import imread

from _paths import ROOT

#: Where the runner under test comes from: the repository, or an older copy.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))

#: The MATLAB runner.
RUN_EXAMPLE_M = SOURCE / 'scripts' / 'matlab_benchmarks' / 'run_example.m'

#: A MATLAB character literal: its quotes, and the text between them with '' standing for '.
MATLAB_LITERAL = r"'((?:[^']|'')*)'"

#: The memory, in bytes, that each point of a figure is taken to need in its vector export.
BYTES_PER_POINT = 6144

#: Two inches by one inch, nothing drawn on the right half: 300 x 150 pixels at 150 dpi.
TEST_SVG = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg width="50.8mm" height="25.4mm" viewBox="0 0 200 100" xmlns="http://www.w3.org/2000/svg" version="1.2">
<path fill="#000000" d="M0,0 L100,0 L100,100 L0,100 L0,0"/>
</svg>
"""

#: The embedded raster of MATLAB's SVG of a transparent figure, as R2025b wrote it, its data cut short.
FIGURE_SIZED_IMAGE = (
    '<image x="0" y="0" width="1273" height="1273" preserveAspectRatio="none" '
    'xlink:href="data:image/png;base64,iVBORw0KGgoAAAANSUh"/>'
)

#: One of the small pattern images in MATLAB's SVG of an opaque contour plot, as R2025b wrote it.
PATTERN_IMAGE = '<image xlink:href="data:image/png;base64, iVBORw0KGgoAAAANSU" x="0" y="0" width="20" height="21" />'


def matlab_function(source: str, name: str) -> str:
    """The text of one function of a MATLAB file, from its function line to the next function line or the end."""
    match = re.search(rf'^function [^\n]*\b{name}\(.*?(?=^function |\Z)', source, re.MULTILINE | re.DOTALL)
    assert match is not None, f'run_example.m has no function {name}'
    return match.group(0)


def matlab_code(source: str) -> str:
    """A MATLAB file's lines that are not comments: the house style puts every comment on a line of its own."""
    return '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith('%'))


def matlab_text(literal_body: str) -> str:
    """The characters a MATLAB literal holds, given the text between its quotes."""
    return literal_body.replace("''", "'")


def shell_word(text: str, source: str) -> str:
    """A string quoted as shell_quoted() in run_example.m quotes it, from the literals in its source."""
    body = matlab_function(source, 'shell_quoted')
    match = re.search(rf"quoted = \['''' strrep\(text, '''', {MATLAB_LITERAL}\) ''''\];", body)
    assert match is not None, 'shell_quoted no longer wraps strrep(text, quote, replacement) in single quotes'
    return "'" + text.replace("'", matlab_text(match.group(1))) + "'"


def rsvg_command(source: str, png_path: Path, svg_path: Path) -> str:
    """The command line redraw_from_vector hands to system() for these two files."""
    body = matlab_function(source, 'redraw_from_vector')
    match = re.search(rf'command = sprintf\({MATLAB_LITERAL}', body)
    assert match is not None, 'redraw_from_vector builds no command with sprintf'
    template = matlab_text(match.group(1))
    assert template.count('%s') == 2, template
    return template.replace('%s', shell_word(str(png_path), source), 1).replace(
        '%s', shell_word(str(svg_path), source), 1
    )


def embedded_image_pattern(source: str) -> str:
    """The regular expression embeds_a_raster() looks for image sizes with."""
    body = matlab_function(source, 'embeds_a_raster')
    match = re.search(rf'sizes = regexp\(svg_text, {MATLAB_LITERAL}, \'tokens\'\);', body)
    assert match is not None, 'embeds_a_raster no longer reads image sizes with one regexp'
    return matlab_text(match.group(1))


def line_pattern(body: str, variable: str, text: str) -> str:
    """The pattern of a MATLAB line `<variable> = regexp(<text>, '...', 'tokens', 'once', 'lineanchors');`."""
    match = re.search(
        rf"{variable} = regexp\({text}, {MATLAB_LITERAL}, 'tokens', 'once', 'lineanchors'\);",
        body,
    )
    assert match is not None, f'no line-anchored regexp of {text} into {variable}'
    return matlab_text(match.group(1))


@pytest.fixture(scope='module')
def source() -> str:
    """The text of the runner under test."""
    return RUN_EXAMPLE_M.read_text()


def test_each_png_is_exported_as_before(source: str) -> None:
    """The PNG is still exportgraphics at 150 dpi, with saveas when it errors, and nothing reads it back before."""
    body = matlab_function(source, 'save_open_figures')
    stock = body.index("exportgraphics(figs(k), target, 'Resolution', 150);")
    fallback = body.index('saveas(figs(k), target);')
    assert stock < fallback
    for later in ('is_blank_render(', 'redraw_from_vector('):
        assert body.index(later) > fallback, later


def test_one_throwaway_export_comes_before_the_first_figure_is_timed(source: str) -> None:
    """The throwaway export runs once, before the loop, and each figure's clock starts at its own export."""
    body = matlab_function(source, 'save_open_figures')
    loop = body.index('for k = 1:numel(figs)')
    assert body.count('wait_for_renderer(') == 1
    assert body.index('wait_for_renderer(scratch);') < loop
    timed = re.search(r'started = tic;\s+try\s+exportgraphics\(figs\(k\), target', body[loop:])
    assert timed is not None, 'the export is not timed on its own'
    assert 'export_s = toc(started);' in body[loop:]

    # The throwaway figure is hidden, exported into the run's folder under its own try, and then closed
    drain = matlab_function(source, 'wait_for_renderer')
    assert "throwaway = figure('Visible', 'off');" in drain
    exported = re.search(
        r"try\s+exportgraphics\(throwaway, fullfile\(scratch, 'throwaway\.png'\), 'Resolution', 150\);"
        r'\s+catch (\w+)\s+fprintf\(2, ',
        drain,
    )
    assert exported is not None, 'the throwaway export is not guarded, or not written into the folder'
    assert drain.index('close(throwaway);') > exported.end()


def test_an_error_in_the_throwaway_export_or_the_read_back_is_noted_and_the_figures_go_on(source: str) -> None:
    """wait_for_renderer and is_blank_render are each called inside a try whose catch writes to stderr."""
    body = matlab_function(source, 'save_open_figures')
    waited = re.search(r'try\s+wait_for_renderer\(scratch\);\s+catch (\w+)\s+fprintf\(2, ', body)
    assert waited is not None, 'an error in the throwaway export escapes save_open_figures'
    read_back = re.search(
        r'try\s+blank = is_blank_render\(target\);\s+catch (\w+)\s+blank = false;\s+fprintf\(2, ',
        body,
    )
    assert read_back is not None, 'an error in reading a PNG back escapes save_open_figures'

    # The decision follows the guard, so a PNG that could not be read is kept as the export wrote it
    decision = re.search(r'if blank\s+redraw_from_vector\(', body)
    assert decision is not None and decision.start() > read_back.end()

    # In redraw_from_vector, everything after the reason and the clock runs inside its try
    redraw = matlab_function(source, 'redraw_from_vector')
    before_try = matlab_code(redraw[: redraw.index('\ntry\n')]).split('\n', 1)[1]
    statements = [line.strip() for line in before_try.splitlines() if line.strip()]
    assert statements == [
        "reason = sprintf('the export came back blank after %.1f s', export_s);",
        'redraw_started = tic;',
    ], statements


def test_intermediate_files_go_in_the_jobs_scratch_inside_a_job_and_under_tmp_outside_one(source: str) -> None:
    """No file is named by tempname() alone; inside a SLURM job the folder is made in TMPDIR, unless that is not
    an absolute path or is /tmp, /var/tmp or below them; otherwise under the repository's tmp/; and it is removed
    when save_open_figures returns."""
    assert re.search(r'tempname\(\s*\)', matlab_code(source)) is None, 'a file is named in the system temporary folder'

    # The job's scratch: TMPDIR, inside a job, when it is absolute and is not the system's temporary folder
    scratch = matlab_function(source, 'export_scratch')
    assert "job_tmp = getenv('TMPDIR');" in scratch
    usable = re.search(
        r"usable_job_tmp = startsWith\(job_tmp, '/'\) && ~startsWith\(\[job_tmp '/'\], \{([^}]*)\}\);", scratch
    )
    assert usable is not None, 'TMPDIR is not checked for an absolute path outside the system temporary folders'
    assert re.findall(MATLAB_LITERAL, usable.group(1)) == ['/tmp/', '/var/tmp/']
    chosen = re.search(
        r"if ~isempty\(getenv\('SLURM_JOB_ID'\)\) && usable_job_tmp\s+root = job_tmp;\s+else\s+root = fullfile\(",
        scratch,
    )
    assert chosen is not None, 'the folder is not made in the job scratch inside a job, and under tmp/ outside'
    assert 'folder = tempname(root);' in scratch
    assert re.search(r'\[made, message\] = mkdir\(folder\);', scratch)

    # Made at the start of save_open_figures, and removed whichever way it returns
    body = matlab_function(source, 'save_open_figures')
    assert body.index('scratch = export_scratch();') < body.index('for k = 1:numel(figs)')
    assert 'cleanup = onCleanup(@() remove_scratch(scratch));' in body
    assert "rmdir(folder, 's');" in matlab_function(source, 'remove_scratch')

    # The redraw's two files are in that folder
    redraw = matlab_function(source, 'redraw_from_vector')
    assert "vector_file = fullfile(scratch, sprintf('figure_%03d.svg', k));" in redraw
    assert "raster_file = fullfile(scratch, sprintf('figure_%03d.png', k));" in redraw


def test_the_tmp_outside_a_job_is_the_repositorys_as_run_example_finds_the_repository(source: str) -> None:
    """export_scratch's tmp/ is as many folders above the file as the file lies below the repository root, which is
    how far run_example climbs to the repository itself."""
    depth = len(RUN_EXAMPLE_M.relative_to(SOURCE).parts)

    # run_example: the file's folder, then two folders up
    this_dir = re.search(r"^this_dir = ((?:fileparts\()+)mfilename\('fullpath'\)\)+;$", source, re.MULTILINE)
    proj_dir = re.search(r'^proj_dir = ((?:fileparts\()+)this_dir\)+;$', source, re.MULTILINE)
    assert this_dir is not None and proj_dir is not None, 'run_example no longer finds the repository from its path'
    assert this_dir.group(1).count('fileparts(') + proj_dir.group(1).count('fileparts(') == depth

    # export_scratch: the same climb in one expression, then tmp/
    scratch = matlab_function(source, 'export_scratch')
    climb = re.search(r"\w+ = fullfile\(((?:fileparts\()+)mfilename\('fullpath'\)(\)+), 'tmp'\);", scratch)
    assert climb is not None, 'export_scratch no longer finds the repository from its path'
    assert climb.group(1).count('fileparts(') == len(climb.group(2)) == depth


def test_a_blank_png_is_redrawn_from_the_vector_export(source: str) -> None:
    """The PNG is read back, and a blank one goes to redraw_from_vector with the seconds its export took."""
    body = matlab_function(source, 'save_open_figures')
    assert re.search(r'blank = is_blank_render\(target\);', body)
    redrawn = re.search(
        r'if blank\s+redraw_from_vector\(figs\(k\), target, scratch, export_s, k, example_name\);\s+end', body
    )
    assert redrawn is not None, 'a blank PNG is not sent to the redraw, or not on its own condition'

    # Blank is a handful of colours: the renderer's failure has two, a drawn figure hundreds
    detector = matlab_function(source, 'is_blank_render')
    assert re.search(r'blank = numel\(unique\(.*\)\) < 16;', detector), detector


def test_a_png_that_is_not_blank_is_kept_however_long_its_export_took(source: str) -> None:
    """Nothing but blankness sends a PNG to the redraw: no time limit, and no condition on the export's time."""
    assert 'slow_export_s' not in matlab_code(source), 'a time limit on the export is still set or passed'
    body = matlab_code(matlab_function(source, 'save_open_figures'))
    redraw = matlab_code(matlab_function(source, 'redraw_from_vector'))

    # The one call of the redraw is the first statement under `if blank`, with nothing else in that condition
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    calls = [n for n, line in enumerate(lines) if line.startswith('redraw_from_vector(')]
    assert len(calls) == 1, calls
    assert lines[calls[0] - 1] == 'if blank', lines[calls[0] - 1]

    # The export's time is measured and handed on for the note, and no branch or loop reads it or a clock
    export_time = re.compile(r'\bexport_s\b')
    assert [line for line in lines if export_time.search(line)] == [
        'export_s = toc(started);',
        'redraw_from_vector(figs(k), target, scratch, export_s, k, example_name);',
    ]
    for text in (body, redraw):
        for line in text.splitlines():
            if re.match(r'\s*(?:if|elseif|while|switch)\b', line):
                assert export_time.search(line) is None and 'toc(' not in line, line

    # The redraw takes no verdict on the PNG beyond its being called: its reason is always that it came back blank
    signature = 'function redraw_from_vector(fig, target, scratch, export_s, k, example_name)'
    assert redraw.splitlines()[0] == signature, redraw.splitlines()[0]
    assert redraw.count('reason = ') == 1 and "reason = sprintf('the export came back blank after" in redraw


def test_the_redraw_forces_vectors_and_leaves_transparent_figures_alone(source: str) -> None:
    """Transparency is checked first, the SVG is forced to vector content, and an SVG holding a raster is not used."""
    body = matlab_function(source, 'redraw_from_vector')
    transparency = body.index('if has_transparency(fig)')
    vector_export = body.index("exportgraphics(fig, vector_file, 'ContentType', 'vector');")
    shell = body.index('[status, output] = system(command);')
    assert transparency < vector_export < body.index('if embeds_a_raster(vector_file, target)') < shell

    # The blank check comes before the PNG is replaced
    assert body.index('if is_blank_render(raster_file)') < body.index('movefile(raster_file, target')

    # A redraw not used keeps the exported PNG and says so on stderr
    failure = body[body.index('catch redraw_err') :]
    assert re.search(r'catch redraw_err\s+fprintf\(2, ', failure), failure
    assert 'delete(target)' not in body


def test_both_notes_of_the_redraw_give_the_seconds_it_took(source: str) -> None:
    """The redraw's clock starts before its try, and the note of a redraw used and of one not used each print it."""
    body = matlab_function(source, 'redraw_from_vector')
    assert body.index('redraw_started = tic;') < body.index('\ntry\n')
    used = re.search(r"fprintf\(2, 'note: figure %d of %s was drawn from its vector export, [^']*%\.1f s\\n'", body)
    assert used is not None, 'the note of a redraw used gives no time'
    assert body.index('toc(redraw_started)') > used.start()
    failure = body[body.index('catch redraw_err') :]
    assert re.search(r"\(after %\.1f s\)\\n'\]", failure), failure
    assert 'toc(redraw_started)' in failure


def test_no_vector_export_is_tried_that_may_need_more_memory_than_the_run_has_left(source: str) -> None:
    """The memory the figure's points may need is set against the memory left, and either failing stops the redraw."""
    body = matlab_function(source, 'redraw_from_vector')
    order = [
        body.index('if has_transparency(fig)'),
        body.index('points = drawn_points(fig);'),
        body.index('need_mib = vector_export_need_mib(points);'),
        body.index('[left_mib, unread] = memory_left_mib();'),
        body.index('if isnan(left_mib)'),
        body.index('if need_mib > left_mib'),
        body.index("exportgraphics(fig, vector_file, 'ContentType', 'vector');"),
    ]
    assert order == sorted(order), order

    # Each of the two checks raises, so that the catch keeps the exported PNG and says why
    for check in ('if isnan(left_mib)', 'if need_mib > left_mib'):
        following = body[body.index(check) :].split('\n', 2)[1]
        assert following.lstrip().startswith("error('run_example:"), following

    # bytes_per_point for each point, in MiB
    need = matlab_function(source, 'vector_export_need_mib')
    constant = re.search(r'bytes_per_point = (\d+);', need)
    assert constant is not None and int(constant.group(1)) == BYTES_PER_POINT
    assert 'need_mib = points * bytes_per_point / 1048576;' in need


def test_drawn_points_counts_contour_lines_and_each_objects_largest_data(source: str) -> None:
    """A contour counts the columns of its ContourMatrix; any other object the largest of its X, Y and Z data."""
    body = matlab_function(source, 'drawn_points')
    assert 'for drawn = findall(fig)' in body
    assert "if isprop(drawn, 'ContourMatrix')" in body
    assert "count = count + size(get(drawn, 'ContourMatrix'), 2);" in body
    assert "for data_name = {'XData', 'YData', 'ZData'}" in body
    assert 'held = max(held, numel(get(drawn, data_name{1})));' in body


@pytest.mark.skipif(not Path('/proc/self/cgroup').exists(), reason='no /proc/self/cgroup on this machine')
def test_the_memory_left_is_read_from_this_machines_cgroup_and_meminfo(source: str) -> None:
    """The patterns memory_left_mib reads /proc/self/cgroup and /proc/meminfo with find what this machine writes."""
    body = matlab_function(source, 'memory_left_mib')

    # MATLAB's 'lineanchors' is re.MULTILINE: the unified hierarchy's line, and the available memory
    cgroup_pattern = line_pattern(body, 'relative', 'cgroup_text')
    cgroup_match = re.search(cgroup_pattern, Path('/proc/self/cgroup').read_text(), re.MULTILINE)
    if cgroup_match is None:
        pytest.skip('this machine has no unified cgroup hierarchy')
    assert (Path('/sys/fs/cgroup' + cgroup_match.group(1)) / 'memory.current').exists()
    available = re.search(line_pattern(body, 'available', 'meminfo'), Path('/proc/meminfo').read_text(), re.MULTILINE)
    assert available is not None and int(available.group(1)) > 0

    # Every cgroup from the process's own up, memory.max less memory.current wherever memory.max is a number
    assert "folder = ['/sys/fs/cgroup' relative{1}];" in body
    assert "if ~strcmp(limit, 'max')" in body
    assert 'left_mib = min(left_mib, (str2double(limit) - used) / 1048576);' in body
    assert 'folder = fileparts(folder);' in body
    assert re.search(r'catch read_err\s+left_mib = NaN;', body)


def test_transparency_is_any_alpha_other_than_one(source: str) -> None:
    """Face, edge and marker alphas are all read, and one taken from data counts as transparent."""
    body = matlab_function(source, 'has_transparency')
    assert "{'FaceAlpha', 'EdgeAlpha', 'MarkerFaceAlpha', 'MarkerEdgeAlpha'}" in body
    assert "findall(fig, '-property', alpha_name{1})" in body
    assert re.search(r'if ischar\(alpha\) \|\| isstring\(alpha\) \|\| any\(alpha < 1\)', body), body


def test_the_embedded_raster_pattern_reads_both_forms_matlab_writes(source: str) -> None:
    """The figure-sized image of a transparent figure is found, and so is a pattern image, each with its size."""
    pattern = embedded_image_pattern(source)
    assert re.findall(pattern, FIGURE_SIZED_IMAGE) == [('1273', '1273')]
    assert re.findall(pattern, PATTERN_IMAGE) == [('20', '21')]

    # A quarter of the PNG's pixels is the line: the figure-sized image is above it and the pattern far below
    body = matlab_function(source, 'embeds_a_raster')
    image_pixels = r'str2double\(sizes\{n\}\{1\}\) \* str2double\(sizes\{n\}\{2\}\)'
    assert re.search(image_pixels + r' >= 0\.25 \* png_info\.Width \* png_info\.Height', body), body


def test_shell_quoted_keeps_a_path_with_spaces_and_quotes_one_word(source: str, tmp_path: Path) -> None:
    """The shell reads back exactly the path shell_quoted() was given, quotes and spaces included."""
    awkward = str(tmp_path / "a figure's file 'one'.png")
    printed = subprocess.run(
        ['/bin/sh', '-c', 'printf %s ' + shell_word(awkward, source)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert printed.stdout == awkward


@pytest.mark.skipif(shutil.which('rsvg-convert') is None, reason='rsvg-convert is not on PATH')
def test_the_redraw_command_draws_the_svg_at_150_dpi_on_white(source: str, tmp_path: Path) -> None:
    """The runner's command line turns an SVG two inches by one into a 300 x 150 PNG, white where nothing is drawn."""
    folder = tmp_path / "plots with a 'quote'"
    folder.mkdir()
    svg_path = folder / 'figure.svg'
    svg_path.write_text(TEST_SVG)
    png_path = folder / 'figure.png'
    finished = subprocess.run(
        ['/bin/sh', '-c', rsvg_command(source, png_path, svg_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert finished.returncode == 0, finished.stderr

    # 150 dpi, and the undrawn half painted white rather than left transparent
    image = imread(png_path)
    assert image.shape[:2] == (150, 300)
    assert image[75, 50, :3].max() < 0.05
    assert image[75, 250, :3].min() > 0.95
    if image.shape[2] == 4:
        assert image[75, 250, 3] > 0.95


def run_example_body(source: str) -> str:
    """The text of run_example itself, the file's first function."""
    return matlab_function(source, 'run_example')


def test_the_figures_are_named_by_the_capture_key_and_an_earlier_runs_go_before_the_example_runs(source: str) -> None:
    """The name comes from figure_key, the older figures go under that name, then the example runs and is saved."""
    body = matlab_code(run_example_body(source))
    named = body.index('example_name = figure_key(example_path, proj_dir);')
    removed = body.index('remove_older_figures(plots_dir, example_name);')
    runs = body.index('run_isolated(example_path);')
    saved = body.index('save_open_figures(plots_dir, example_name);')
    assert named < removed < runs < saved
    assert 'fileparts(example_path)' not in body


def test_the_capture_and_the_figures_share_one_derivation_of_the_key(source: str) -> None:
    """capture_destination and figure_key both call capture_key, and only capture_key turns a path into a key."""
    code = matlab_code(source)
    assert code.count("strrep(fullfile(sub, base), filesep, '__')") == 1
    assert "key = strrep(fullfile(sub, base), filesep, '__');" in matlab_function(source, 'capture_key')
    for caller in ('capture_destination', 'figure_key'):
        assert 'key = capture_key(example_path, proj_dir);' in matlab_function(source, caller), caller
    assert "dest = fullfile(capture_dir, [key '.mat']);" in matlab_function(source, 'capture_destination')


def test_a_file_under_no_root_names_its_figures_by_its_file_name_and_says_so(source: str) -> None:
    """figure_key falls back to the file name only when capture_key gives none, and notes it on stderr."""
    body = matlab_code(matlab_function(source, 'figure_key'))
    fallback = body.index('if isempty(key)')
    assert body.index('[~, key] = fileparts(example_path);') > fallback
    assert body.index('fprintf(2, ') > fallback
    assert 'so it has no capture key' in body


def test_only_an_earlier_runs_figures_of_the_example_are_deleted(source: str) -> None:
    """remove_older_figures deletes the files <key>_fig<NNN>.png and no other name, and never a directory."""
    body = matlab_code(matlab_function(source, 'remove_older_figures'))
    match = re.search(
        rf"older_figure = \['\^' regexptranslate\('escape', example_name\) {MATLAB_LITERAL}\];",
        body,
    )
    assert match is not None, 'remove_older_figures no longer anchors the escaped key and a figure suffix'
    pattern = re.compile('^' + re.escape('kinetics__glucose_exsy_a') + matlab_text(match.group(1)))
    deleted = ['kinetics__glucose_exsy_a_fig001.png', 'kinetics__glucose_exsy_a_fig012.png']
    kept = [
        'kinetics__glucose_exsy_a_figure.png',
        'kinetics__glucose_exsy_a_fig003.png.part',
        'kinetics__glucose_exsy_ab_fig001.png',
        'kinetics__glucose_exsy_b_fig001.png',
        'fitting__nmr_kinetics__glucose_exsy_a_fig002.png',
        'glucose_exsy_a_fig002.png',
    ]
    assert [name for name in deleted + kept if pattern.search(name)] == deleted
    assert "~listed.isdir && ~isempty(regexp(listed.name, older_figure, 'once'))" in body
    assert body.index('delete(fullfile(plots_dir, listed.name));') > body.index('~listed.isdir')
