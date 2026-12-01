"""scripts/sync_reference.py rebuilds the MATLAB reference from a pin and an overlay, and refuses everything else.

THE CONTRACT. The script checks the overlay, Validation/spinach-overlay/,
against its manifest, Validation/corpus/reference_fixes.tsv; clones a
repository; checks out the pin; writes the overlay over it; and leaves the
directory it was asked for only when that holds the recorded tree, committed,
with every file on disk the blob the commit holds for it. It never writes into
a directory that exists, and every failure exits 1 with a message that names
what failed.

WHAT SHIPS is checked against the reference on disk, Spinach-main-live, and only
against what every copy of it holds, however it was made: upstream's commits,
the pin among them, and the recorded tree. The manifest's rows are the recorded
tree's difference from the pin, the overlay is that tree's content, the record
in the manifest's header names every file each upstream commit changed, and the
notice carries Spinach's licence.

HOW THE SCRIPT IS SHOWN, offline. Two repositories are cloned, each given as a
path: the reference on disk, for the shipped manifest and overlay, and a small
repository made under tmp_path, for manifests that misdescribe it. Every clone
goes under tmp_path, and a check around the whole module asserts that the
reference on disk has the same HEAD and status after the tests as before them.
Each build that must succeed runs under a git configuration of the test's own
that gives no identity, sets core.autocrlf and converts line endings by
attribute, from the global attributes file it names or from the one XDG names.

    the shipped overlay      rebuilds the recorded tree, every file on disk its
                             blob, though git is told to convert every .m file
    a small overlay          adds an executable file, with its mode
    no clone attributes      with the clone's own attributes left empty, a file
                             converted on checkout is refused after the commit
    an existing DIR          refused before anything is cloned; left as it was
    an altered file          refused by its blob id, before anything is cloned
    a file not listed        refused, before anything is cloned
    a listed file missing    refused, before anything is cloned
    one file left out of the manifest and of the overlay
                             the clone is made, and the tree check fails
    a wrong tree row         reported with both ids; DIR is not created
    a wrong status           refused against the pin
    a pin not held           reported before anything is checked out
    a malformed manifest     each kind of malformed row refused, with no clone

A clone of the reference is several hundred MiB, so the cases that make one are
skipped where tmp_path would lie under /tmp; inside a SLURM job TMPDIR is the
job's scratch. The module needs the reference on disk, which
scripts/sync_reference.py builds.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

from _paths import MATLAB, ROOT

#: The script under test: this repository's, or the copy SYNC_REFERENCE_SCRIPT names.
SCRIPT = Path(os.environ.get('SYNC_REFERENCE_SCRIPT', str(ROOT / 'scripts' / 'sync_reference.py'))).resolve()

#: The shipped manifest.
TABLE = ROOT / 'Validation' / 'corpus' / 'reference_fixes.tsv'

#: The shipped overlay.
OVERLAY = ROOT / 'Validation' / 'spinach-overlay'

#: Upstream's commit the overlay is written over.
PIN = 'b4d1b550da25fa4d19c6a44a0acf405d4c6aec36'

#: The recorded tree: the reference the published tables were captured with, as every copy of it holds it.
REFERENCE_TREE = 'a00df5a93b1d4c5b900815603679cda152750985'

#: The file the tree-check case leaves out of the manifest and of the overlay.
LEFT_OUT = 'kernel/step.m'

#: A name under tmp_path that is no repository, for the cases that must stop before a clone.
NOWHERE = 'no-such-repository'

#: An object id that names nothing.
ZEROS = '0' * 40

#: The fixed identity the script commits under, as `git log` prints an author or a committer.
IDENTITY = 'sync_reference <sync_reference@example.invalid>'

#: A line of the manifest's record that names a commit.
COMMIT_LINE = re.compile(r'^#   ([0-9a-f]{40})  (\d{4}-\d{2}-\d{2})  (upstream|local) +(\S.*)$')

#: A line of the manifest's record that names a file the commit above it changed.
FILE_LINE = re.compile(r'^#       (\S+)(  \[pin\])?$')

# Loaded under a name of its own, so that no other import of the script can be served in its place
_spec = importlib.util.spec_from_file_location('sync_reference_under_test', SCRIPT)
assert _spec is not None and _spec.loader is not None, f'cannot load {SCRIPT}'
sync_reference = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sync_reference
_spec.loader.exec_module(sync_reference)

#: A clone of the reference needs room that is not the system's temporary directory.
needs_room = pytest.mark.skipif(
    any(Path(tempfile.gettempdir()).resolve().is_relative_to(Path(top).resolve()) for top in ('/tmp', '/var/tmp')),
    reason='a clone of the reference needs a tmp_path outside /tmp: run in a job, or with TMPDIR="$PWD/tmp"',
)


def git(repository: Path, *arguments: str) -> str:
    """One git command that writes nothing, in a repository, and what it printed."""
    finished = subprocess.run(
        ['git', '--no-optional-locks', '-C', str(repository), *arguments], capture_output=True, text=True, check=True
    )
    return finished.stdout.strip()


def is_ancestor(repository: Path, older: str, newer: str) -> bool:
    """Whether one commit is in the history of another."""
    command = ['git', '--no-optional-locks', '-C', str(repository), 'merge-base', '--is-ancestor', older, newer]
    return subprocess.run(command).returncode == 0


def make(repository: Path, *arguments: str, index: Path | None = None, stdin: str | None = None) -> str:
    """One git command that writes, in a directory the test made, and what it printed."""
    environment = dict(os.environ)
    if index is not None:
        environment['GIT_INDEX_FILE'] = str(index)
    identity = ['-c', 'user.name=Upstream', '-c', 'user.email=upstream@example.invalid', '-c', 'commit.gpgSign=false']
    finished = subprocess.run(
        ['git', '-C', str(repository), *identity, *arguments],
        input=stdin,
        capture_output=True,
        text=True,
        env=environment,
        check=True,
    )
    return finished.stdout.strip()


def files_unlike_their_blobs(repository: Path) -> list[str]:
    """The files of a checkout whose bytes are not the blob its HEAD holds for them, hashed here with no filter."""
    listing = subprocess.run(
        ['git', '--no-optional-locks', '-C', str(repository), 'ls-tree', '-r', '-z', 'HEAD'],
        capture_output=True,
        check=True,
    ).stdout
    unlike = []
    for entry in filter(None, listing.split(b'\0')):
        header, _, path = entry.partition(b'\t')
        content = (repository / path.decode()).read_bytes()
        found = hashlib.sha1(b'blob %d\0' % len(content) + content, usedforsecurity=False).hexdigest()
        if found != header.split(b' ')[2].decode():
            unlike.append(path.decode())
    return unlike


def use_git_that_converts_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, through: str, attributes: str
) -> None:
    """A git configuration of the test's own: no identity, core.autocrlf on, and an attributes file that converts
    line endings, named by the global configuration (through='global') or where XDG puts it (through='xdg')."""
    home = tmp_path / 'converting-git'
    attributes_file = home / 'xdg' / 'git' / 'attributes' if through == 'xdg' else home / 'attributes'
    attributes_file.parent.mkdir(parents=True)
    attributes_file.write_text(attributes, encoding='utf-8')
    lines = ['[user]', '\tuseConfigOnly = true', '[core]', '\tautocrlf = true']
    if through == 'global':
        lines.append(f'\tattributesFile = {attributes_file}')
    else:
        monkeypatch.setenv('XDG_CONFIG_HOME', str(home / 'xdg'))
    configuration = home / 'gitconfig'
    configuration.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(configuration))
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    for name in ('GIT_AUTHOR_NAME', 'GIT_AUTHOR_EMAIL', 'GIT_COMMITTER_NAME', 'GIT_COMMITTER_EMAIL', 'EMAIL'):
        monkeypatch.delenv(name, raising=False)


def manifest_lines() -> list[str]:
    """The shipped manifest's lines."""
    return TABLE.read_text(encoding='utf-8').splitlines()


def use_manifest(tmp_path: Path, lines: list[str], monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a manifest of the caller's and make it the one the script reads."""
    table = tmp_path / 'reference_fixes.tsv'
    table.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    monkeypatch.setattr(sync_reference, 'TABLE', table)
    return table


def use_overlay_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the shipped overlay under tmp_path and make the copy the one the script reads."""
    overlay = tmp_path / 'overlay'
    shutil.copytree(OVERLAY, overlay)
    monkeypatch.setattr(sync_reference, 'OVERLAY', overlay)
    return overlay


def replace_line(lines: list[str], matches: Callable[[str], bool], new_line: str | None) -> list[str]:
    """The lines with the one line that matches replaced, or removed when new_line is None."""
    found = [number for number, line in enumerate(lines) if matches(line)]
    assert len(found) == 1, f'{len(found)} lines match, not one'
    return [*lines[: found[0]], *([] if new_line is None else [new_line]), *lines[found[0] + 1 :]]


def kind_is(kind: str) -> Callable[[str], bool]:
    """Matches the row of one kind."""
    return lambda line: line.startswith(f'{kind}\t')


def file_row_of(path: str) -> Callable[[str], bool]:
    """Matches the file row of one path."""
    return lambda line: line.startswith('file\t') and line.endswith(f'\t{path}')


def run_sync(dest: Path, url: Path) -> int:
    """Run the script as a reader would, and return its exit code."""
    return sync_reference.main(['--url', str(url), '--dest', str(dest)])


@pytest.fixture(scope='module', autouse=True)
def the_reference_on_disk_is_untouched() -> Iterator[None]:
    """The reference's HEAD and status are the same after this module's tests as before them."""
    before = (git(MATLAB, 'rev-parse', 'HEAD'), git(MATLAB, 'status', '--porcelain'))
    yield
    after = (git(MATLAB, 'rev-parse', 'HEAD'), git(MATLAB, 'status', '--porcelain'))
    assert after == before, f'the reference on disk changed during the tests: {before} -> {after}'


@pytest.fixture(autouse=True)
def the_shipped_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The script reads this repository's manifest and overlay, also when it is a copy kept elsewhere."""
    monkeypatch.setattr(sync_reference, 'TABLE', TABLE)
    monkeypatch.setattr(sync_reference, 'OVERLAY', OVERLAY)


# ---------------------------------------------------------------------------
# What ships, against what every copy of the reference holds
# ---------------------------------------------------------------------------


class RecordedCommit(NamedTuple):
    """One commit of the manifest's record, and the files listed under it, each with its [pin] mark."""

    commit: str
    date: str
    origin: str
    subject: str
    files: list[tuple[str, bool]]


def read_record(lines: list[str]) -> list[RecordedCommit]:
    """The record in the manifest's header: each commit, and under it the files it changed."""
    record: list[RecordedCommit] = []
    for line in lines:
        if commit := COMMIT_LINE.match(line):
            recorded_id, recorded_date, recorded_origin, recorded_subject = commit.groups()
            record.append(RecordedCommit(recorded_id, recorded_date, recorded_origin, recorded_subject, []))
        elif listed := FILE_LINE.match(line):
            record[-1].files.append((listed.group(1), listed.group(2) is not None))
    return record


def test_the_reference_on_disk_is_the_recorded_tree() -> None:
    assert git(MATLAB, 'rev-parse', 'HEAD^{tree}') == REFERENCE_TREE, (
        f'{MATLAB} is not the reference the published tables were captured with: build it with '
        'scripts/sync_reference.py'
    )


def test_the_manifest_is_the_recorded_trees_difference_from_the_pin() -> None:
    manifest = sync_reference.read_manifest(TABLE)
    assert (manifest.pin, manifest.tree) == (PIN, REFERENCE_TREE)

    # One row per file the recorded tree changes or adds against the pin: its blob, mode and status
    rows = []
    for line in git(MATLAB, 'diff', '--no-renames', '--raw', '--abbrev=40', PIN, REFERENCE_TREE).splitlines():
        header, path = line.split('\t')
        _, mode, _, blob, status = header.split(' ')
        rows.append((path, blob, mode, status))
    assert [tuple(file) for file in manifest.files] == rows
    assert len(rows) == 35


def test_the_shipped_overlay_is_the_recorded_trees_content() -> None:
    manifest = sync_reference.read_manifest(TABLE)
    contents = sync_reference.overlay_contents(manifest, OVERLAY)
    assert sorted(contents) == sorted(file.path for file in manifest.files)
    for path, content in contents.items():
        recorded = subprocess.run(
            ['git', '--no-optional-locks', '-C', str(MATLAB), 'cat-file', 'blob', f'{REFERENCE_TREE}:{path}'],
            capture_output=True,
            check=True,
        )
        assert content == recorded.stdout, path

    # Beside them, the licence notice and nothing else
    on_disk = sorted(path.relative_to(OVERLAY).as_posix() for path in OVERLAY.rglob('*') if path.is_file())
    assert on_disk == sorted([*contents, 'NOTICE.md'])


def test_the_notice_carries_spinachs_licence() -> None:
    licence = [line for line in git(MATLAB, 'show', f'{REFERENCE_TREE}:LICENSE.md').splitlines() if line.strip()]
    notice = (OVERLAY / 'NOTICE.md').read_text(encoding='utf-8').splitlines()
    assert len(licence) == 4
    assert [line for line in licence if line not in notice] == []


def test_the_record_names_every_file_each_upstream_commit_changed() -> None:
    record = read_record(manifest_lines())
    overlay = {file.path for file in sync_reference.read_manifest(TABLE).files}
    assert [entry.origin for entry in record] == ['upstream'] * 6 + ['local']

    # Upstream's six: each in upstream's history, after the pin and the one before it, as it describes itself
    previous = PIN
    for entry in record[:-1]:
        assert git(MATLAB, 'for-each-ref', '--contains', entry.commit, 'refs/remotes/'), entry.commit
        assert is_ancestor(MATLAB, previous, entry.commit), entry.commit
        date, subject = git(MATLAB, 'log', '-1', '--format=%as%x09%s', entry.commit).split('\t', 1)
        assert (entry.date, entry.subject) == (date, subject)
        changed = git(MATLAB, 'diff-tree', '-r', '--name-only', '--no-commit-id', entry.commit).splitlines()
        assert [path for path, _ in entry.files] == changed, entry.commit
        previous = entry.commit

    # Every file listed is in the overlay, or marked as the pin's copy, which the recorded tree holds
    carried: set[str] = set()
    for entry in record:
        for path, at_pin in entry.files:
            if at_pin:
                assert path not in overlay
                assert git(MATLAB, 'rev-parse', f'{PIN}:{path}') == git(MATLAB, 'rev-parse', f'{REFERENCE_TREE}:{path}')
            else:
                assert path in overlay
                carried.add(path)
    assert carried == overlay

    # The capture's own commit changed each file it lists after the last of upstream's commits to change it
    for path, _ in record[-1].files:
        last_upstream = [entry.commit for entry in record[:-1] if path in dict(entry.files)][-1]
        recorded = git(MATLAB, 'rev-parse', f'{REFERENCE_TREE}:{path}')
        assert git(MATLAB, 'rev-parse', f'{last_upstream}:{path}') != recorded, path

    # The pin's copies are what the capture's own commit returns to the pin's copy, and nine notes that four of
    # upstream's fixes edit, all under the one directory the header names
    restored = {path for path, at_pin in record[-1].files if at_pin}
    notes = [
        (entry.commit, path) for entry in record[:-1] for path, at_pin in entry.files if at_pin and path not in restored
    ]
    assert restored == {'tests/kernel/test_dynamic_remaining_spectral_suite.m'}
    assert len(notes) == 9
    assert len({commit for commit, _ in notes}) == 4
    assert all(path.startswith('interfaces/agents/spinach-knowledge/') for _, path in notes)


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------


def _row_of_left_out_with(lines: list[str], **changes: str) -> list[str]:
    """The lines with the row of LEFT_OUT changed in the fields named."""
    fields = dict(zip(sync_reference.COLUMNS, next(line for line in lines if file_row_of(LEFT_OUT)(line)).split('\t')))
    fields.update(changes)
    return replace_line(lines, file_row_of(LEFT_OUT), '\t'.join(fields[column] for column in sync_reference.COLUMNS))


MALFORMED: list[tuple[str, Callable[[list[str]], list[str]], str]] = [
    ('no header', lambda lines: replace_line(lines, kind_is('kind'), None), 'the first row must name the columns'),
    ('a short row', lambda lines: replace_line(lines, kind_is('tree'), f'tree\t{ZEROS}'), 'has 2 TAB-separated fields'),
    ('an unknown kind', lambda lines: [*lines, f'patch\t{ZEROS}\t-\t-\t-'], "of kind 'patch'"),
    (
        'a short tree id',
        lambda lines: replace_line(lines, kind_is('tree'), 'tree\ta00df5a9\t-\t-\t-'),
        "the tree row holds 'a00df5a9', which is not a full git object id",
    ),
    (
        'a pin with a path',
        lambda lines: replace_line(lines, kind_is('pin'), f'pin\t{PIN}\t-\t-\t{LEFT_OUT}'),
        'the pin row must hold `-` in its mode, status and path fields',
    ),
    (
        'a source that names nothing',
        lambda lines: replace_line(lines, kind_is('source'), 'source\t-\t-\t-\t-'),
        'the source row names no repository',
    ),
    ('two pins', lambda lines: [*lines, f'pin\t{PIN}\t-\t-\t-'], 'and holds 1, 2, 1 and 35'),
    ('no tree', lambda lines: replace_line(lines, kind_is('tree'), None), 'and holds 1, 1, 0 and 35'),
    ('no file', lambda lines: [line for line in lines if not line.startswith('file\t')], 'and holds 1, 1, 1 and 0'),
    (
        'a short blob id',
        lambda lines: _row_of_left_out_with(lines, value='1a21c161'),
        "holds '1a21c161', which is not a full git blob id",
    ),
    ('a mode no file has', lambda lines: _row_of_left_out_with(lines, mode='100664'), "gives mode '100664'"),
    ('a deletion', lambda lines: _row_of_left_out_with(lines, status='D'), "gives status 'D'"),
    ('a path that climbs out', lambda lines: _row_of_left_out_with(lines, path='../kernel/step.m'), 'is .. or .git'),
    ('a path into .git', lambda lines: _row_of_left_out_with(lines, path='.git/config'), 'is .. or .git'),
    ('an absolute path', lambda lines: _row_of_left_out_with(lines, path='/kernel/step.m'), 'is not a relative path'),
    ('a path not plain', lambda lines: _row_of_left_out_with(lines, path='kernel//step.m'), 'is not a relative path'),
    ('the notice as a path', lambda lines: _row_of_left_out_with(lines, path='NOTICE.md'), "overlay's licence notice"),
    (
        'a path twice',
        lambda lines: [*lines, next(line for line in lines if file_row_of(LEFT_OUT)(line))],
        f'these paths have more than one row: {LEFT_OUT}',
    ),
]


@pytest.mark.parametrize(('change', 'said'), [case[1:] for case in MALFORMED], ids=[case[0] for case in MALFORMED])
def test_a_malformed_manifest_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: Callable[[list[str]], list[str]],
    said: str,
) -> None:
    table = use_manifest(tmp_path, change(manifest_lines()), monkeypatch)
    with pytest.raises(sync_reference.Refused, match=re.escape(said)):
        sync_reference.read_manifest(table)

    # Through the command line it is exit code 1, before any directory is made
    dest = tmp_path / 'reference'
    assert run_sync(dest, tmp_path / NOWHERE) == 1
    assert said in capsys.readouterr().err
    assert not dest.exists() and not dest.with_name('reference.partial').exists()


def test_a_missing_manifest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sync_reference, 'TABLE', tmp_path / 'absent.tsv')
    assert run_sync(tmp_path / 'reference', tmp_path / NOWHERE) == 1
    assert 'absent.tsv is missing' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The refusals before any clone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('existing', ['reference', 'reference.partial'])
def test_an_existing_directory_is_refused_and_left_as_it_was(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], existing: str
) -> None:
    dest = tmp_path / 'reference'
    occupied = tmp_path / existing
    occupied.mkdir()
    (occupied / 'kept.txt').write_text('mine\n', encoding='utf-8')

    # The URL names nothing, so a clone that started would fail with another message
    assert run_sync(dest, tmp_path / NOWHERE) == 1
    assert f'{occupied} exists, and this script never writes into an existing tree' in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == [existing]
    assert [path.name for path in occupied.iterdir()] == ['kept.txt']
    assert (occupied / 'kept.txt').read_text(encoding='utf-8') == 'mine\n'


def test_an_altered_overlay_file_is_refused_by_its_blob_id_before_any_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay = use_overlay_copy(tmp_path, monkeypatch)
    with (overlay / LEFT_OUT).open('a', encoding='utf-8') as handle:
        handle.write('% one line more\n')
    altered = make(tmp_path, 'hash-object', '--stdin', stdin=(overlay / LEFT_OUT).read_text(encoding='utf-8'))
    recorded = next(file.blob for file in sync_reference.read_manifest(TABLE).files if file.path == LEFT_OUT)

    dest = tmp_path / 'reference'
    assert run_sync(dest, tmp_path / NOWHERE) == 1
    printed = capsys.readouterr()
    assert f'{LEFT_OUT}: blob {altered}, and the manifest records {recorded}' in printed.err
    assert 'cloning' not in printed.out
    assert not dest.exists() and not dest.with_name('reference.partial').exists()


def test_a_file_the_manifest_does_not_list_is_refused_before_any_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay = use_overlay_copy(tmp_path, monkeypatch)
    (overlay / 'kernel' / 'stray.m').write_text('function stray\nend\n', encoding='utf-8')
    assert run_sync(tmp_path / 'reference', tmp_path / NOWHERE) == 1
    assert 'holds files the manifest does not list:\n  kernel/stray.m\n' in capsys.readouterr().err


def test_a_manifest_without_a_file_the_overlay_holds_is_refused_before_any_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_manifest(tmp_path, replace_line(manifest_lines(), file_row_of(LEFT_OUT), None), monkeypatch)
    assert run_sync(tmp_path / 'reference', tmp_path / NOWHERE) == 1
    assert f'holds files the manifest does not list:\n  {LEFT_OUT}\n' in capsys.readouterr().err


def test_a_listed_file_missing_from_the_overlay_is_refused_before_any_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay = use_overlay_copy(tmp_path, monkeypatch)
    (overlay / LEFT_OUT).unlink()
    assert run_sync(tmp_path / 'reference', tmp_path / NOWHERE) == 1
    assert f'lacks files the manifest lists:\n  {LEFT_OUT}\n' in capsys.readouterr().err


def test_git_runs_with_the_fixed_identity_and_no_inherited_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in sync_reference.REPOSITORY_VARIABLES:
        monkeypatch.setenv(name, '/somewhere/else')
    monkeypatch.setenv('GIT_AUTHOR_NAME', 'A Reader')
    environment = sync_reference.git_environment()
    assert not set(sync_reference.REPOSITORY_VARIABLES) & set(environment)
    assert {name: environment.get(name) for name in ('GIT_AUTHOR_NAME', 'GIT_COMMITTER_NAME')} == {
        'GIT_AUTHOR_NAME': 'sync_reference',
        'GIT_COMMITTER_NAME': 'sync_reference',
    }
    assert (
        environment.get('GIT_AUTHOR_EMAIL')
        == environment.get('GIT_COMMITTER_EMAIL')
        == 'sync_reference@example.invalid'
    )


# ---------------------------------------------------------------------------
# A small repository and overlay, cloned under tmp_path
# ---------------------------------------------------------------------------


class SmallUpstream(NamedTuple):
    """A small repository, and the manifest that describes the small overlay over its one commit."""

    repository: Path
    pin: str
    tree: str
    lines: list[str]


#: The small repository's files at its one commit.
SMALL_PIN_FILES = {'README.md': 'upstream\n', 'kernel/step.m': 'function step\nend\n'}

#: The small overlay: each file's mode, status and content.
SMALL_OVERLAY = {
    'etc/run.sh': ('100755', 'A', '#!/bin/sh\necho run\n'),
    'kernel/step.m': ('100644', 'M', 'function step\n% fixed\nend\n'),
    'tests/test_step.m': ('100644', 'A', 'function test_step\nend\n'),
}


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SmallUpstream:
    """A repository of two files at its one commit, and an overlay that changes one and adds two, one executable."""
    repository = tmp_path / 'small'
    for path, text in SMALL_PIN_FILES.items():
        (repository / path).parent.mkdir(parents=True, exist_ok=True)
        (repository / path).write_text(text, encoding='utf-8')
    make(repository, 'init', '--quiet')
    make(repository, 'add', '--', *SMALL_PIN_FILES)
    make(repository, 'commit', '--quiet', '--no-verify', '-m', 'the pin')
    pin = make(repository, 'rev-parse', 'HEAD')

    overlay = tmp_path / 'small-overlay'
    for path, (_, _, text) in SMALL_OVERLAY.items():
        (overlay / path).parent.mkdir(parents=True, exist_ok=True)
        (overlay / path).write_text(text, encoding='utf-8')
    (overlay / 'NOTICE.md').write_text('not a file of the small repository\n', encoding='utf-8')

    # The tree the overlay must leave, built by git alone, in an index of the test's own
    index = tmp_path / 'expected.index'
    make(repository, 'read-tree', pin, index=index)
    rows = []
    for path, (mode, status, text) in SMALL_OVERLAY.items():
        blob = make(repository, 'hash-object', '-w', '--stdin', stdin=text)
        make(repository, 'update-index', '--add', '--cacheinfo', f'{mode},{blob},{path}', index=index)
        rows.append(f'file\t{blob}\t{mode}\t{status}\t{path}')
    tree = make(repository, 'write-tree', index=index)

    lines = [
        'kind\tvalue\tmode\tstatus\tpath',
        f'source\t{repository}\t-\t-\t-',
        f'pin\t{pin}\t-\t-\t-',
        f'tree\t{tree}\t-\t-\t-',
        *rows,
    ]
    use_manifest(tmp_path, lines, monkeypatch)
    monkeypatch.setattr(sync_reference, 'OVERLAY', overlay)
    return SmallUpstream(repository, pin, tree, lines)


@pytest.mark.parametrize('through', ['global', 'xdg'])
def test_a_small_overlay_is_built_from_the_manifests_source_file_for_file(
    small: SmallUpstream,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    through: str,
) -> None:
    # A git that would write every file it checks out with CRLF endings, and that has no identity to commit under
    use_git_that_converts_line_endings(tmp_path, monkeypatch, through=through, attributes='* text eol=crlf\n')

    # No --url: the manifest's source, the small repository, is cloned
    dest = tmp_path / 'built'
    status = sync_reference.main(['--dest', str(dest)])
    printed = capsys.readouterr()
    assert status == 0, printed.err

    # The recorded tree, committed, and every file on disk its blob: the pin's files as git checked them out too
    assert git(dest, 'rev-parse', 'HEAD^{tree}') == small.tree
    assert git(dest, 'status', '--porcelain') == ''
    assert files_unlike_their_blobs(dest) == []
    assert (dest / 'README.md').read_bytes() == b'upstream\n'
    assert git(dest, 'rev-parse', 'HEAD~1') == small.pin
    assert git(dest, 'log', '-1', '--format=%an <%ae>|%cn <%ce>') == f'{IDENTITY}|{IDENTITY}'

    # The executable file has its mode in the commit and in the working tree; the notice is not copied
    assert git(dest, 'ls-files', '--stage', '--', 'etc/run.sh').startswith('100755 ')
    assert os.access(dest / 'etc' / 'run.sh', os.X_OK)
    assert not (dest / 'NOTICE.md').exists()
    assert f'cloning {small.repository}' in printed.out
    assert '3 files' in printed.out and '(1 changed, 2 added)' in printed.out
    assert f'tree     {small.tree}' in printed.out


def test_a_file_converted_on_checkout_is_refused_after_the_commit(
    small: SmallUpstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The clone's own attributes left empty, so that the reader's convert the pin's files as git checks them out
    use_git_that_converts_line_endings(tmp_path, monkeypatch, through='global', attributes='* text eol=crlf\n')
    monkeypatch.setattr(sync_reference, 'NEUTRAL_ATTRIBUTES', '')
    dest = tmp_path / 'built'
    assert run_sync(dest, small.repository) == 1
    said = capsys.readouterr().err
    assert '1 of the 4 files in the working tree are not, byte for byte, the blobs the commit holds' in said
    assert 'among them: README.md.' in said
    assert not dest.exists()

    # The tree was the recorded one, and git, reading the file through the reader's attributes, saw no change
    partial = dest.with_name('built.partial')
    assert git(partial, 'rev-parse', 'HEAD^{tree}') == small.tree
    assert git(partial, 'status', '--porcelain') == ''
    assert files_unlike_their_blobs(partial) == ['README.md']
    assert (partial / 'README.md').read_bytes() == b'upstream\r\n'


def test_a_wrong_tree_row_is_reported_with_both_ids(
    small: SmallUpstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_manifest(tmp_path, replace_line(small.lines, kind_is('tree'), f'tree\t{ZEROS}\t-\t-\t-'), monkeypatch)
    dest = tmp_path / 'built'
    assert run_sync(dest, small.repository) == 1
    said = capsys.readouterr().err
    assert 'the overlay on the pin is not the recorded tree' in said
    assert f'built:    {small.tree}' in said
    assert f'recorded: {ZEROS}' in said

    # The name the harness reads is never given to a tree that failed the check
    assert not dest.exists()
    assert dest.with_name('built.partial').is_dir()
    assert 'built.partial is left as it stood' in said


WRONG_STATUSES = [
    ('a changed file marked A', 'kernel/step.m', 'A', 'kernel/step.m is marked A, and the pin has it'),
    ('an added file marked M', 'tests/test_step.m', 'M', 'tests/test_step.m is marked M, and the pin does not have it'),
]


@pytest.mark.parametrize(
    ('path', 'status', 'said'), [case[1:] for case in WRONG_STATUSES], ids=[case[0] for case in WRONG_STATUSES]
)
def test_a_wrong_status_is_refused_against_the_pin(
    small: SmallUpstream,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
    status: str,
    said: str,
) -> None:
    kind, blob, mode, _, _ = next(line for line in small.lines if file_row_of(path)(line)).split('\t')
    changed = replace_line(small.lines, file_row_of(path), f'{kind}\t{blob}\t{mode}\t{status}\t{path}')
    use_manifest(tmp_path, changed, monkeypatch)
    dest = tmp_path / 'built'
    assert run_sync(dest, small.repository) == 1
    assert said in capsys.readouterr().err
    assert not dest.exists()


def test_a_wrong_status_of_a_file_the_overlay_leaves_as_the_pin_has_it_is_refused(
    small: SmallUpstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    text = SMALL_PIN_FILES['README.md']
    (sync_reference.OVERLAY / 'README.md').write_text(text, encoding='utf-8')
    blob = make(small.repository, 'hash-object', '--stdin', stdin=text)
    use_manifest(tmp_path, [*small.lines, f'file\t{blob}\t100644\tM\tREADME.md'], monkeypatch)
    dest = tmp_path / 'built'
    assert run_sync(dest, small.repository) == 1
    assert 'README.md is marked M, and the pin has the same file' in capsys.readouterr().err
    assert not dest.exists()


def test_a_pin_the_clone_does_not_hold_is_reported(
    small: SmallUpstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    absent = 'f' * 40
    use_manifest(tmp_path, replace_line(small.lines, kind_is('pin'), f'pin\t{absent}\t-\t-\t-'), monkeypatch)
    dest = tmp_path / 'built'
    assert run_sync(dest, small.repository) == 1
    assert f'{small.repository} does not hold the pin, commit {absent}' in capsys.readouterr().err
    assert not dest.exists()

    # Reported before the pin is checked out: the clone has no working file yet
    assert [path.name for path in dest.with_name('built.partial').iterdir()] == ['.git']


# ---------------------------------------------------------------------------
# The reference on disk, cloned under tmp_path
# ---------------------------------------------------------------------------


@needs_room
def test_the_shipped_overlay_rebuilds_the_recorded_tree_file_for_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A git that would check out every .m file of Spinach's with CRLF endings, and has no identity to commit under
    use_git_that_converts_line_endings(tmp_path, monkeypatch, through='global', attributes='*.m text eol=crlf\n')
    dest = tmp_path / 'reference'
    status = run_sync(dest, MATLAB)
    printed = capsys.readouterr()
    with capsys.disabled():
        print(f'\n{printed.out}{printed.err}', end='')
    assert status == 0, printed.err

    # The proof the script gives, read again from the directory it left, and every file on disk is its blob
    assert git(dest, 'rev-parse', 'HEAD^{tree}') == REFERENCE_TREE
    assert git(dest, 'status', '--porcelain') == ''
    assert files_unlike_their_blobs(dest) == []
    assert git(dest, 'rev-parse', '--abbrev-ref', 'HEAD') == 'reference-2.13-fixes'
    assert git(dest, 'rev-parse', 'HEAD~1') == PIN
    assert git(dest, 'log', '-1', '--format=%an <%ae>|%cn <%ce>') == f'{IDENTITY}|{IDENTITY}'
    assert not dest.with_name('reference.partial').exists()

    # The one commit changes the files the manifest lists, as it says, and the notice stays behind
    manifest = sync_reference.read_manifest(TABLE)
    changed = git(dest, 'diff', '--no-renames', '--name-status', PIN, 'HEAD').splitlines()
    assert changed == [f'{file.status}\t{file.path}' for file in manifest.files]
    assert not (dest / 'NOTICE.md').exists()

    # What it printed: the pin, the overlay and the tree
    assert f'pin      {PIN}' in printed.out
    assert f'overlay  35 files from {sync_reference.shown(OVERLAY)} (31 changed, 4 added)' in printed.out
    assert f'tree     {REFERENCE_TREE}  as recorded in' in printed.out


@needs_room
def test_a_manifest_and_an_overlay_without_one_file_fail_the_tree_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay = use_overlay_copy(tmp_path, monkeypatch)
    (overlay / LEFT_OUT).unlink()
    use_manifest(tmp_path, replace_line(manifest_lines(), file_row_of(LEFT_OUT), None), monkeypatch)
    dest = tmp_path / 'reference'
    assert run_sync(dest, MATLAB) == 1
    said = capsys.readouterr().err
    assert 'the overlay on the pin is not the recorded tree' in said
    assert f'recorded: {REFERENCE_TREE}' in said
    assert not dest.exists()

    # What it built is the recorded tree with the pin's copy of that one file, as git builds it in an index of the
    # test's own, inside the clone the script left
    partial = dest.with_name('reference.partial')
    index = tmp_path / 'expected.index'
    make(partial, 'read-tree', REFERENCE_TREE, index=index)
    pin_mode, _, pin_blob = git(partial, 'ls-tree', PIN, '--', LEFT_OUT).split('\t')[0].split(' ')
    make(partial, 'update-index', '--cacheinfo', f'{pin_mode},{pin_blob},{LEFT_OUT}', index=index)
    expected = make(partial, 'write-tree', index=index)
    assert expected != REFERENCE_TREE
    assert f'built:    {expected}' in said
