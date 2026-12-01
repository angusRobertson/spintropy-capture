"""`instrument_examples.py stage` and `workdir`: a run's template, and a working root per example.

WHY THIS TEST EXISTS. MATLAB's run() changes into the example's own folder, and
the example then reads and writes by paths relative to that folder. One
shared staging tree for every run gets three things wrong:

  * examples climb out of examples/ -- `../../etc/phantoms/...` and
    `../../../kernel/grids/...` -- and fail in a tree with no etc/ or kernel/
    beside its examples/;
  * folders staged as links into Spinach-main-live/ let a save() in the cwd
    write into the reference, and examples save over files upstream tracks;
  * one tree per run lets a consumer read what its producer saved earlier in
    the same run (tm_1igv_lcurve after tm_1igv_distr_fit, kernel_application
    after kernel_from_antenna), so an answer depends on the order of the list.

The script builds a TEMPLATE for each run (`stage DEST [--pristine]`):
examples/ copied, the instrumented copies laid over it unless --pristine, and
every other top-level entry of the mirror except scratch/ and dot-entries
linked. Each example then runs from a WORKING ROOT of its own (`workdir
TEMPLATE REL_M DEST`): its own folder holds real copies of its files, every
other entry of examples/ is a link into the template, and the top-level entries
are links to the mirror's.

WHAT THE ASSERTIONS REST ON. Not on the code of stage() or workdir(): on
upstream's own relative literals, read out of Spinach-main-live/examples/**/*.m
(read-only) and materialised in a miniature mirror under tmp/, and on the
operating system's own path resolution, `os.path.realpath`, which is what
MATLAB's file functions meet once run() has changed into the example's folder.
A literal that is the head of a computed name (grid_quality's
`['../../../kernel/grids/rep_2ang_' num2str(n) 'pts_sph.mat']`) is materialised
as its folder prefix plus one file of upstream's that the name can produce. The
writes in (3) and (7) are the hazards above: a write through a link lands in
its target, and producers and consumers share a folder.

The numbered assertions are those the layout was designed against:

  (1) every materialised literal resolves from a working root exactly as from
      the mirror's folder: etc/ and kernel/ to the mirror's file, examples/ to
      the TEMPLATE's copy and never to the mirror's;
  (2) the template's examples/ holds no link at any depth, every pristine file
      is byte-identical, and the instrumented copy is laid over only on overlay;
  (3) a working root's own folder holds real copies, and a write there -- the
      OC-MQMAS save of ct_pulse.mat, an edit of the example's own .m, a new
      file -- reaches neither the template nor the mirror;
  (4) the template links the mirror's top level except scratch/ and
      dot-entries, a working root carries the same link targets, and a sibling
      under its examples/ links into the template;
  (5) the five refusals, each a SystemExit;
  (6) no `examples` entry appears beside either destination;
  (7) two working roots in one folder are independent, and removing one
      leaves the other intact;
  (8) main() exits non-zero on a malformed command line;
  (9) a subdirectory of the own folder is a link to the template's.

Three tests go beyond the nine, each from what the layout requires rather than
from its listed assertions, and say so (`test_change_field_*`): the other
refusals workdir() owes (an absolute REL_M, an empty component, a template
whose examples/ is a link), and main()'s two command lines as a run gives
them. Two more come from a review (`test_review_*`): stage() refuses a mirror
whose examples/ holds a link, and a premise test says that upstream's holds
none, so that (2) cannot pass on a mirror it was never written for.

NOTHING HERE WRITES OUTSIDE tmp/. Every tree is built under a fresh
`tempfile.mkdtemp(dir=ROOT / 'tmp')`, never under /tmp, and every write the
test makes on MATLAB's behalf first checks that its target resolves inside that
tree, so a layout that linked back into Spinach-main-live/ fails the test
instead of writing through to the reference.

WHICH SCRIPT IS UNDER TEST. `scripts/instrument_examples.py` of the repository
named by the environment variable B1_TEST_ROOT, by default this one. A mutation
run points it at a private tree that holds the mutant. Run
this file in a pytest process of its own when B1_TEST_ROOT is set: the module
is imported by name, and the module-level check below refuses to collect if a
module of that name was already imported from another root.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

from _paths import MATLAB_EXAMPLES, ROOT

#: The repository whose scripts/ is under test: this one, or a private tree.
SCRIPTS_ROOT = Path(os.path.abspath(os.environ.get('B1_TEST_ROOT', str(ROOT))))

if not (SCRIPTS_ROOT / 'scripts' / 'instrument_examples.py').is_file():
    raise RuntimeError(f'B1_TEST_ROOT={SCRIPTS_ROOT} holds no scripts/instrument_examples.py to test')

sys.path.insert(0, str(SCRIPTS_ROOT / 'scripts'))
sys.path.insert(0, str(SCRIPTS_ROOT / 'scripts' / 'lib'))

import instrument_examples as ie  # noqa: E402

# A module of this name imported earlier in the same session from another root
# would be served from the cache in place of the one named, and a mutation run
# would then test the unmutated script and record a survivor that never ran.
if Path(ie.__file__).parent != SCRIPTS_ROOT / 'scripts':
    raise RuntimeError(
        f'instrument_examples was imported from {ie.__file__}, not from {SCRIPTS_ROOT / "scripts"}: '
        'run this file in a pytest process of its own when B1_TEST_ROOT is set'
    )

#: A quoted relative literal as upstream writes one: single quotes, starting '../'.
LITERAL = re.compile(r"'((?:\.\./)+[^'\n]*)'")

#: Any quoted literal, for the tail of a computed name.
QUOTED = re.compile(r"'([^'\n]*)'")

#: The OC-MQMAS case study: optimisations that save their waveform by a bare name.
SMELKO = 'optimal_control/case_studies/Smelko_ChemRxiv_2026'

#: The example given an instrumented copy: it climbs to ../../etc.
INSTRUMENTED = 'imaging/phase_encoding_2d.m'

#: The subdirectory placed in the Smelko folder, for (9).
DATA = 'data'

#: Appended to the pristine bytes to make the instrumented copy, so the two differ.
INSTRUMENT_MARK = b"\n% instrumented copy written by test_instrument_stage.py\nspinach_capture('fid',fid);\n"


class Literal(NamedTuple):
    """One quoted relative literal of upstream, and where the test makes it land."""

    rel_m: str
    literal: str
    materialised: str
    target: str


def ends_a_concatenation_head(literal: str, text: str, start: int, end: int) -> bool:
    """Whether the literal is the head of a computed name rather than a whole path.

    `['../../../kernel/grids/rep_2ang_' num2str(n) 'pts_sph.mat']` is one: the
    literal opens a concatenation that goes on after it. A literal that names a
    folder, ending '/', is one too.
    """
    if literal.endswith('/'):
        return True
    before = text[:start].rstrip(' \t')
    after = text[end:].lstrip(' \t')
    return before.endswith('[') and not after.startswith(']')


def materialise(source: Path, text: str, match: re.Match[str]) -> str:
    """The path the test resolves for a literal: the literal, or its folder plus one file.

    For a computed name, the one file is the first, in sorted order, of the
    files in upstream's folder that the name can produce: the head, anything,
    then the last quoted piece of the same concatenation.
    """
    literal = match.group(1)
    if not ends_a_concatenation_head(literal, text, match.start(), match.end()):
        return literal
    prefix, _, head = literal.rpartition('/')
    line_end = text.find('\n', match.end())
    rest = text[match.end() : None if line_end < 0 else line_end]
    pieces = QUOTED.findall(rest.split(']', 1)[0])
    tail = pieces[-1] if pieces else ''
    folder = source.parent / prefix
    pattern = f'{glob.escape(head)}*{glob.escape(tail)}'
    candidates = sorted(entry.name for entry in folder.glob(pattern) if entry.is_file())
    if not candidates:
        raise RuntimeError(f'{source}: the computed name {literal!r} ... {tail!r} matches no file in {folder}')
    return f'{prefix}/{candidates[0]}'


@functools.lru_cache(maxsize=1)
def upstream_literals() -> tuple[Literal, ...]:
    """Every quoted '../' literal of Spinach-main-live/examples/**/*.m, read-only."""
    found: list[Literal] = []
    for source in sorted(MATLAB_EXAMPLES.rglob('*.m')):
        rel_m = source.relative_to(MATLAB_EXAMPLES).as_posix()
        text = source.read_text(errors='replace')
        for match in LITERAL.finditer(text):
            materialised = materialise(source, text, match)
            target = posixpath.normpath(posixpath.join('examples', posixpath.dirname(rel_m), materialised))
            # A literal that leaves the mirror altogether cannot be materialised inside it
            if target == '..' or target.startswith('../'):
                raise RuntimeError(f'{rel_m}: {match.group(1)!r} leaves Spinach-main-live/ ({target})')
            found.append(Literal(rel_m, match.group(1), materialised, target))
    return tuple(found)


def write_file(path: Path, data: bytes) -> None:
    """Write a file of the miniature, making its parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exit_status(code: object) -> int:
    """The process exit status CPython gives a SystemExit carrying `code`."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    return 1


def write_inside(boundary: Path, path: Path, mode: str, data: bytes) -> None:
    """Write as MATLAB's save() or an edit would, but never through a link out of the bench.

    `open` follows links, as MATLAB does, so a write through a link lands in its
    target. The target must still lie inside the bench: a layout that links
    back into the real Spinach-main-live/ fails here, before anything is written.
    """
    resolved = os.path.realpath(path)
    if not resolved.startswith(os.path.realpath(boundary) + os.sep):
        pytest.fail(f'refusing to write {path}: it resolves to {resolved}, outside the bench {boundary}')
    with open(path, mode) as handle:
        handle.write(data)


def tree_state(top: Path) -> dict[str, tuple[str, str]]:
    """Every entry under `top`, without following links: a link's target, a file's hash."""
    state: dict[str, tuple[str, str]] = {}
    for current, directories, files in os.walk(top, followlinks=False):
        for name in [*directories, *files]:
            path = Path(current) / name
            relative = path.relative_to(top).as_posix()
            if path.is_symlink():
                state[relative] = ('link', os.readlink(path))
            elif path.is_dir():
                state[relative] = ('dir', '')
            else:
                state[relative] = ('file', sha256(path))
    return state


def files_under(top: Path) -> set[str]:
    """The relative path of every entry under `top` that is not a directory, links included."""
    return {path for path, (kind, _) in tree_state(top).items() if kind != 'dir'}


def names(directory: Path) -> set[str]:
    """The entries of one directory."""
    return {entry.name for entry in directory.iterdir()}


def run_main(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    """main() on a command line, and the exit status a process would have had."""
    monkeypatch.setattr(sys, 'argv', ['instrument_examples.py', *arguments])
    try:
        ie.main()
    except SystemExit as stop:
        return exit_status(stop.code)
    return 0


class Bench:
    """A miniature mirror built from upstream's literals, and a place to stage into."""

    def __init__(self, work: Path, literals: tuple[Literal, ...]) -> None:
        self.work = work
        self.live = work / 'Spinach-main-live'
        self.reference = self.live / 'examples'
        self.generated = work / 'Validation' / 'matlab-examples'
        self.run = work / 'run'
        self.literals = literals

    def build(self) -> None:
        """Write the miniature: upstream's examples and their targets, and the rest the assertions need."""
        # Every example that carries a literal, with upstream's own bytes
        for rel_m in sorted({entry.rel_m for entry in self.literals}):
            write_file(self.reference / rel_m, (MATLAB_EXAMPLES / rel_m).read_bytes())

        # Every literal's target, a stub naming itself
        for entry in self.literals:
            target = self.live / entry.target
            if not target.exists():
                write_file(target, f'miniature target {entry.target}\n'.encode())

        # The top level: what the template links, and what it must not
        write_file(self.live / 'fix_path.m', b'% miniature fix_path.m\n')
        write_file(self.live / 'scratch' / '.gitignore', b'*\n')
        write_file(self.live / '.git' / 'HEAD', b'ref: refs/heads/main\n')
        write_file(self.live / '.gitignore', b'scratch/\n')
        (self.live / 'etc').mkdir(exist_ok=True)
        (self.live / 'kernel').mkdir(exist_ok=True)

        # The OC-MQMAS case study, with upstream's own bytes
        for name in ('ct_selective.m', 'mq_excitation.m', 'ct_pulse.mat'):
            write_file(self.reference / SMELKO / name, (MATLAB_EXAMPLES / SMELKO / name).read_bytes())

        # A data/ subdirectory in the Smelko folder, nested one level
        write_file(self.reference / SMELKO / DATA / 'readme.txt', b'miniature data\n')
        write_file(self.reference / SMELKO / DATA / 'nested' / 'inner.dat', b'miniature nested data\n')

        # One instrumented copy, different from its pristine .m
        pristine = (self.reference / INSTRUMENTED).read_bytes()
        write_file(self.generated / INSTRUMENTED, pristine + INSTRUMENT_MARK)
        self.run.mkdir()

    def template(self, name: str = 'template', overlay: bool = True) -> Path:
        """stage() into run/<name>."""
        destination = self.run / name
        ie.stage(destination, overlay)
        return destination

    def working_root(self, template: Path, rel_m: str, name: str) -> Path:
        """workdir() into run/work/<name>."""
        destination = self.run / 'work' / name
        ie.workdir(template, rel_m, destination)
        return destination


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    """A miniature tree under tmp/, with the script's paths pointed at it."""
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=scratch, prefix='instrument-stage-'))
    try:
        built = Bench(work, upstream_literals())
        built.build()
        monkeypatch.setattr(ie, 'ROOT', work)
        monkeypatch.setattr(ie, 'LIVE', built.live)
        monkeypatch.setattr(ie, 'REFERENCE', built.reference)
        monkeypatch.setattr(ie, 'GENERATED', built.generated)
        yield built
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_upstream_still_climbs_out_of_examples() -> None:
    """The premise of (1): upstream's literals still reach etc/, kernel/ and examples/.

    If upstream stopped climbing, (1) would pass while testing nothing, so the
    absence fails here instead.
    """
    literals = upstream_literals()
    kinds = {entry.target.split('/')[0] for entry in literals}
    assert {'etc', 'kernel', 'examples'} <= kinds, kinds
    assert any(entry.literal.startswith('../../examples/') for entry in literals)
    assert any(entry.literal != entry.materialised for entry in literals), 'no computed name left to materialise'
    assert any(entry.rel_m == INSTRUMENTED for entry in literals), f'{INSTRUMENTED} carries no literal any more'


def test_review_upstream_examples_hold_no_link() -> None:
    """The premise of (2) and of stage()'s link refusal: upstream's examples/ holds no link.

    A link there would be refused by every stage(), and so stop every MATLAB
    run; this says so in the suite first.
    """
    links = [
        os.path.join(folder, name)
        for folder, directories, files in os.walk(MATLAB_EXAMPLES)
        for name in [*directories, *files]
        if os.path.islink(os.path.join(folder, name))
    ]
    assert not links, f'links under Spinach-main-live/examples/: {links}'


def test_the_oc_mqmas_writers_save_by_a_bare_name_upstream() -> None:
    """The premise of (3) and (7): the Smelko examples save into their own folder."""
    selective = (MATLAB_EXAMPLES / SMELKO / 'ct_selective.m').read_text(errors='replace')
    excitation = (MATLAB_EXAMPLES / SMELKO / 'mq_excitation.m').read_text(errors='replace')
    assert "save('ct_pulse.mat'" in selective
    assert "save(['mq_exc_'" in excitation


def test_1_every_upstream_literal_resolves_from_a_working_root_as_from_the_mirror(bench: Bench) -> None:
    """(1): the climbing literals resolve, and examples/ targets land in the template."""
    template = bench.template()
    mirror = os.path.realpath(bench.live)
    by_example: dict[str, list[Literal]] = {}
    for entry in bench.literals:
        by_example.setdefault(entry.rel_m, []).append(entry)

    problems: list[str] = []
    checked = 0
    for index, (rel_m, entries) in enumerate(sorted(by_example.items())):
        root = bench.working_root(template, rel_m, f'{index:03d}')
        folder = posixpath.dirname(rel_m)
        for entry in entries:
            checked += 1
            from_mirror = os.path.realpath(os.path.join(bench.reference / folder, entry.materialised))
            from_root = os.path.realpath(os.path.join(root / 'examples' / folder, entry.materialised))
            # The fixture materialised every literal, so each resolves from the mirror
            if not os.path.isfile(from_mirror):
                problems.append(f'{rel_m}: {entry.materialised!r} does not resolve in the miniature mirror')
                continue
            if not os.path.exists(from_root):
                problems.append(f'{rel_m}: {entry.materialised!r} resolves from the mirror, not from its working root')
                continue
            # Where it must land: its own folder's copy, the template's copy, or the mirror's file
            if entry.target.startswith(f'examples/{folder}/'):
                expected = os.path.realpath(root / entry.target)
            elif entry.target.startswith('examples/'):
                expected = os.path.realpath(template / entry.target)
                if from_root.startswith(mirror + os.sep):
                    problems.append(f'{rel_m}: {entry.materialised!r} resolves into the mirror, {from_root}')
            else:
                expected = from_mirror
            if from_root != expected:
                problems.append(f'{rel_m}: {entry.materialised!r} resolves to {from_root}, expected {expected}')

    assert checked == len(bench.literals) > 0
    assert not problems, '\n'.join(problems)


@pytest.mark.parametrize('overlay', [True, False], ids=['overlay', 'pristine'])
def test_2_the_template_is_a_real_copy_and_carries_the_copy_only_on_overlay(bench: Bench, overlay: bool) -> None:
    """(2): no link under examples/, pristine bytes, and the instrumented copy only on overlay."""
    template = bench.template(overlay=overlay)
    staged = template / 'examples'
    instrumented = bench.generated / INSTRUMENTED

    # The fixture's copy must differ from its pristine, or the overlay check is vacuous
    assert instrumented.read_bytes() != (bench.reference / INSTRUMENTED).read_bytes()

    # No link at any depth, and exactly the mirror's files
    links = sorted(path for path, (kind, _) in tree_state(staged).items() if kind == 'link')
    assert not links, f'links under the template examples/: {links}'
    assert files_under(staged) == files_under(bench.reference)

    # Each file's bytes: the overlay's for the instrumented one on overlay, the pristine otherwise
    mismatched = []
    for relative in sorted(files_under(bench.reference)):
        source = instrumented if (overlay and relative == INSTRUMENTED) else bench.reference / relative
        if (staged / relative).read_bytes() != source.read_bytes():
            mismatched.append(relative)
    assert not mismatched, f'not byte-identical to {"the overlay" if overlay else "the pristine tree"}: {mismatched}'


@pytest.mark.parametrize('rel_m', [f'{SMELKO}/ct_selective.m', INSTRUMENTED])
def test_3_an_own_folder_holds_real_copies_of_the_template_folder(bench: Bench, rel_m: str) -> None:
    """(3), first half: every regular file of the template's folder is a real file of the root."""
    template = bench.template()
    root = bench.working_root(template, rel_m, 'root')
    folder = posixpath.dirname(rel_m)
    own = root / 'examples' / folder
    staged = template / 'examples' / folder
    inside_root = os.path.realpath(root) + os.sep

    # The own folder is a real directory with the template folder's entries
    assert own.is_dir() and not own.is_symlink(), f'{own} is not a real directory'
    assert names(own) == names(staged)

    # Each regular file is a regular file of the root itself, with the template's bytes
    problems = []
    for entry in sorted(staged.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        copy = own / entry.name
        if copy.is_symlink() or not copy.is_file():
            problems.append(f'{entry.name}: not a regular file')
        elif not os.path.realpath(copy).startswith(inside_root):
            problems.append(f'{entry.name}: resolves outside its working root, to {os.path.realpath(copy)}')
        elif copy.read_bytes() != entry.read_bytes():
            problems.append(f'{entry.name}: bytes differ from the template')
    assert not problems, '\n'.join(problems)


def test_3_a_save_in_the_smelko_working_root_reaches_neither_template_nor_mirror(bench: Bench) -> None:
    """(3), second half, and the OC-MQMAS case: ct_selective's save stays in its own root.

    ct_selective.m saves `ct_pulse.mat` into its cwd over a file upstream
    tracks. Run from its working root, the save, an edit of its own .m and a
    new file must change neither the template nor the mirror.
    """
    template = bench.template()
    root = bench.working_root(template, f'{SMELKO}/ct_selective.m', 'ct_selective')
    own = root / 'examples' / SMELKO

    # The files the writes must not reach, hashed, and both trees as they stand
    watched = {
        'template ct_pulse.mat': template / 'examples' / SMELKO / 'ct_pulse.mat',
        'template ct_selective.m': template / 'examples' / SMELKO / 'ct_selective.m',
        'mirror ct_pulse.mat': bench.reference / SMELKO / 'ct_pulse.mat',
        'mirror ct_selective.m': bench.reference / SMELKO / 'ct_selective.m',
    }
    before = {label: sha256(path) for label, path in watched.items()}
    template_before = tree_state(template / 'examples')
    mirror_before = tree_state(bench.live)
    saved = b'written by the test, as save() in the cwd would\n'

    # MATLAB's save() in the example's cwd, its own .m edited, and a file new to the folder
    previous = os.getcwd()
    os.chdir(own)
    try:
        write_inside(bench.work, Path('ct_pulse.mat'), 'wb', saved)
        write_inside(bench.work, Path('ct_selective.m'), 'ab', b'\n% appended by the test\n')
        write_inside(bench.work, Path('mq_exc_5q.mat'), 'wb', b'a file the folder did not hold\n')
    finally:
        os.chdir(previous)

    # Neither the template nor the mirror moved, and the save landed in the root
    after = {label: sha256(path) for label, path in watched.items()}
    assert after == before
    assert tree_state(template / 'examples') == template_before
    assert tree_state(bench.live) == mirror_before
    assert (own / 'ct_pulse.mat').read_bytes() == saved


def test_4_the_template_links_the_mirror_and_a_working_root_links_the_template(bench: Bench) -> None:
    """(4): top-level links to the mirror, no scratch/ or dot-entries, siblings into the template."""
    template = bench.template()
    expected = {entry.name for entry in bench.live.iterdir() if entry.name != 'scratch' and entry.name[0] != '.'}

    # The template's top level
    for absent in ('scratch', '.git', '.gitignore'):
        assert not os.path.lexists(template / absent), f'the template carries {absent}'
    assert names(template) == expected
    assert (template / 'examples').is_dir() and not (template / 'examples').is_symlink()
    for name in sorted(expected - {'examples'}):
        assert (template / name).is_symlink(), f'template {name} is not a link'
        assert os.path.realpath(template / name) == os.path.realpath(bench.live / name), name
    for name in ('etc', 'kernel'):
        assert os.path.realpath(template / name) == os.path.realpath(bench.live / name)

    # A working root's top level: the template's link targets, never a link to a link
    root = bench.working_root(template, f'{SMELKO}/ct_selective.m', 'root')
    assert names(root) == names(template)
    for name in sorted(expected - {'examples'}):
        assert (root / name).is_symlink(), f'working root {name} is not a link'
        assert os.readlink(root / name) == os.readlink(template / name), name
        assert os.path.realpath(root / name) == os.path.realpath(bench.live / name), name

    # Down the path to the own folder: every sibling links into the template
    siblings = 0
    level_root, level_template = root / 'examples', template / 'examples'
    for part in Path(SMELKO).parts:
        assert level_root.is_dir() and not level_root.is_symlink(), level_root
        assert names(level_root) == names(level_template), level_root
        for entry in sorted(level_template.iterdir()):
            if entry.name == part:
                continue
            siblings += 1
            sibling = level_root / entry.name
            assert sibling.is_symlink(), f'{sibling} is not a link'
            assert os.path.realpath(sibling) == os.path.realpath(entry), f'{sibling} does not link into the template'
        level_root, level_template = level_root / part, level_template / part
    assert siblings > 0


def test_5_stage_refuses_a_destination_that_is_not_empty(bench: Bench) -> None:
    """(5): stage() deletes nothing, so a non-empty destination is refused and kept."""
    destination = bench.run / 'occupied'
    marker = destination / 'marker.txt'
    write_file(marker, b'left here before stage()\n')

    # Refused, and the marker is all the destination holds
    with pytest.raises(SystemExit) as refusal:
        ie.stage(destination, True)
    assert exit_status(refusal.value.code) != 0
    assert marker.read_bytes() == b'left here before stage()\n'
    assert names(destination) == {'marker.txt'}


def test_5_workdir_refuses_a_destination_that_is_not_empty(bench: Bench) -> None:
    """(5): workdir() into a non-empty destination is refused, and the destination kept."""
    template = bench.template()
    destination = bench.run / 'work' / 'occupied'
    marker = destination / 'marker.txt'
    write_file(marker, b'left here before workdir()\n')

    # Refused, and the marker is all the destination holds
    with pytest.raises(SystemExit) as refusal:
        ie.workdir(template, INSTRUMENTED, destination)
    assert exit_status(refusal.value.code) != 0
    assert marker.read_bytes() == b'left here before workdir()\n'
    assert names(destination) == {'marker.txt'}


@pytest.mark.parametrize(
    'rel_m',
    [
        'imaging/no_such_example.m',
        'imaging/../imaging/phase_encoding_2d.m',
        '../examples/imaging/phase_encoding_2d.m',
        f'{SMELKO}/ct_pulse.mat',
    ],
    ids=['absent', 'dotdot-inside', 'dotdot-leading', 'not-dot-m'],
)
def test_5_workdir_refuses_a_rel_m_it_cannot_honour(bench: Bench, rel_m: str) -> None:
    """(5): absent from the template, carrying '..', or not a .m: refused, and nothing made.

    The '..' and non-.m forms each name a regular file that exists, so only the
    form itself can be the reason for the refusal.
    """
    template = bench.template()
    destination = bench.run / 'work' / 'refused'

    # Refused before anything is made
    with pytest.raises(SystemExit) as refusal:
        ie.workdir(template, rel_m, destination)
    assert exit_status(refusal.value.code) != 0
    assert not os.path.lexists(destination)


def test_6_no_examples_entry_appears_beside_either_destination(bench: Bench) -> None:
    """(6): no sibling `examples` link is made beside the template or the working root."""
    template = bench.template()
    root = bench.working_root(template, INSTRUMENTED, 'root')

    # Nothing beside either destination, under any name
    assert not os.path.lexists(template.parent / 'examples')
    assert not os.path.lexists(root.parent / 'examples')
    assert names(bench.run) == {'template', 'work'}
    assert names(bench.run / 'work') == {'root'}


def test_7_two_working_roots_in_one_folder_are_independent(bench: Bench) -> None:
    """(7): ct_selective's save is not visible to mq_excitation, and removing one root spares the other.

    mqmas_efficiency.m loads what ct_selective and mq_excitation save, from the
    same folder; one tree per run would hand it whatever an earlier example of
    the list left there.
    """
    # Both trees as they stand, and the two files the consumer would read
    template = bench.template()
    template_before = tree_state(template / 'examples')
    mirror_before = tree_state(bench.live)
    pulse = (template / 'examples' / SMELKO / 'ct_pulse.mat').read_bytes()
    excitation = (template / 'examples' / SMELKO / 'mq_excitation.m').read_bytes()

    # A save in the first root, before the second exists
    first = bench.working_root(template, f'{SMELKO}/ct_selective.m', 'first')
    write_inside(bench.work, first / 'examples' / SMELKO / 'ct_pulse.mat', 'wb', b'saved in the first root\n')
    second = bench.working_root(template, f'{SMELKO}/mq_excitation.m', 'second')
    assert (second / 'examples' / SMELKO / 'ct_pulse.mat').read_bytes() == pulse

    # Writes in the first after the second exists: an edit, and a new file
    write_inside(bench.work, first / 'examples' / SMELKO / 'mq_excitation.m', 'ab', b'\n% edited in the first\n')
    write_inside(bench.work, first / 'examples' / SMELKO / 'mq_exc_5q.mat', 'wb', b'new in the first root\n')
    assert (second / 'examples' / SMELKO / 'mq_excitation.m').read_bytes() == excitation
    assert not os.path.lexists(second / 'examples' / SMELKO / 'mq_exc_5q.mat')

    # Removing the first, as a run does when its example ends, leaves the second whole and every link of it live
    second_before = tree_state(second)
    subprocess.run(['rm', '-rf', '--', str(first)], check=True)
    assert not os.path.lexists(first)
    assert tree_state(second) == second_before
    dangling = [path for path, (kind, _) in second_before.items() if kind == 'link' and not (second / path).exists()]
    assert not dangling, f'links of the second root left dangling: {dangling}'
    assert tree_state(template / 'examples') == template_before
    assert tree_state(bench.live) == mirror_before


@pytest.mark.parametrize(
    'arguments',
    [('stage',), ('stage', '{destination}', '--bogus'), ('workdir', '{template}', INSTRUMENTED)],
    ids=['stage-without-dest', 'stage-bogus-flag', 'workdir-two-arguments'],
)
def test_8_main_exits_non_zero_on_a_malformed_command_line(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...]
) -> None:
    """(8): a usage error is refused, and nothing is built."""
    template = bench.template()
    destination = bench.run / 'refused'
    filled = [argument.format(destination=destination, template=template) for argument in arguments]
    listing = names(bench.run)

    # A non-zero status, and nothing new beside the template
    assert run_main(monkeypatch, *filled) != 0
    assert not os.path.lexists(destination)
    assert names(bench.run) == listing


def test_9_a_subdirectory_of_the_own_folder_links_to_the_templates(bench: Bench) -> None:
    """(9): the own folder's data/ is a link to the template's data/, which is real."""
    template = bench.template()
    root = bench.working_root(template, f'{SMELKO}/ct_selective.m', 'root')
    data = root / 'examples' / SMELKO / DATA
    staged = template / 'examples' / SMELKO / DATA

    # A link to the template's real data/, reaching its nested files
    assert staged.is_dir() and not staged.is_symlink()
    assert data.is_symlink(), f'{data} is not a link'
    assert os.path.realpath(data) == os.path.realpath(staged)
    nested = Path(DATA) / 'nested' / 'inner.dat'
    assert (root / 'examples' / SMELKO / nested).read_bytes() == (template / 'examples' / SMELKO / nested).read_bytes()


@pytest.mark.parametrize('form', ['absolute', 'empty-component'])
def test_change_field_workdir_refuses_an_absolute_rel_m_or_an_empty_component(bench: Bench, form: str) -> None:
    """Beyond the nine, from what the layout requires: REL_M is relative and has no empty component.

    Both forms name a regular .m that exists, so only the form can be the
    reason. Joined under the template, an absolute REL_M replaces the
    template's path altogether, so it could name a file anywhere.
    """
    template = bench.template()
    rel_m = str(template / 'examples' / INSTRUMENTED) if form == 'absolute' else INSTRUMENTED.replace('/', '//')
    destination = bench.run / 'work' / 'refused'

    # Refused before anything is made
    with pytest.raises(SystemExit) as refusal:
        ie.workdir(template, rel_m, destination)
    assert exit_status(refusal.value.code) != 0
    assert not os.path.lexists(destination)


def test_change_field_workdir_refuses_a_template_whose_examples_is_a_link(bench: Bench) -> None:
    """Beyond the nine, from what the layout requires: the template's examples/ must be a real directory."""
    template = bench.template()

    # The template's layout, with examples/ a link to the template's rather than a directory
    impostor = bench.run / 'impostor'
    impostor.mkdir()
    for entry in sorted(template.iterdir()):
        target = os.readlink(entry) if entry.is_symlink() else str(entry)
        (impostor / entry.name).symlink_to(target)
    destination = bench.run / 'work' / 'refused'

    # Refused before anything is made
    with pytest.raises(SystemExit) as refusal:
        ie.workdir(impostor, INSTRUMENTED, destination)
    assert exit_status(refusal.value.code) != 0
    assert not os.path.lexists(destination)


@pytest.mark.parametrize('kind', ['file', 'directory'])
def test_review_stage_refuses_a_mirror_whose_examples_hold_a_link(bench: Bench, kind: str) -> None:
    """From the review: a link under the mirror's examples/ is refused, before anything is made.

    Copied as a link, it would reach the template and every working root of its
    folder, and a save through it, or an overlay onto it, would land at its
    target. The links here point out of examples/, into the miniature's etc/.
    """
    target = bench.live / 'etc' / ('linked.mat' if kind == 'file' else 'linked')
    if kind == 'file':
        write_file(target, b'a file outside examples/\n')
    else:
        target.mkdir()
    link = bench.reference / SMELKO / target.name
    link.symlink_to(os.path.relpath(target, link.parent))
    destination = bench.run / 'template'

    # Refused, naming the link, and the destination never made
    with pytest.raises(SystemExit) as refusal:
        ie.stage(destination, True)
    assert exit_status(refusal.value.code) != 0
    assert f'{SMELKO}/{target.name}' in str(refusal.value.code), refusal.value.code
    assert not os.path.lexists(destination)


def test_change_field_main_builds_what_the_runners_command_lines_ask_for(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beyond the nine, from what the layout requires: `stage DEST [--pristine]` and `workdir T R D`.

    A run calls the script, not the functions, so the flag that turns the
    overlay off is its only way to run the pristine files, with no capture.
    """
    # A run without capture: the pristine .m
    pristine = bench.run / 'pristine'
    assert run_main(monkeypatch, 'stage', str(pristine), '--pristine') == 0
    assert (pristine / 'examples' / INSTRUMENTED).read_bytes() == (bench.reference / INSTRUMENTED).read_bytes()

    # A capturing run: the instrumented copy
    overlaid = bench.run / 'overlaid'
    assert run_main(monkeypatch, 'stage', str(overlaid)) == 0
    assert (overlaid / 'examples' / INSTRUMENTED).read_bytes() == (bench.generated / INSTRUMENTED).read_bytes()

    # The worker's command line: a working root whose .m is a real copy of the template's
    root = bench.run / 'work' / 'one'
    assert run_main(monkeypatch, 'workdir', str(overlaid), INSTRUMENTED, str(root)) == 0
    staged = root / 'examples' / INSTRUMENTED
    assert staged.is_file() and not staged.is_symlink()
    assert staged.read_bytes() == (bench.generated / INSTRUMENTED).read_bytes()
