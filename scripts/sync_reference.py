"""Rebuild the MATLAB reference the published tables were captured with.

The harness compares the Python port with MATLAB Spinach. Spinach is its
author's code, and the harness does not include it: a reader clones it from
upstream's public repository. The capture did not run a commit that upstream
published. It ran one commit of upstream's, the pin, with files changed or
added by six of upstream's later fixes of its own bugs and by one commit of the
capture's own. The harness ships those files, as the capture ran them, under
Validation/spinach-overlay/. This script writes them over a clone of upstream
at the pin, and proves that the result is the tree the capture ran.

    .venv/bin/python scripts/sync_reference.py
    .venv/bin/python scripts/sync_reference.py --url URL --dest DIR

URL is the manifest's source, upstream's repository, by default. It may be any
clone that holds the pin, a local path included. DIR is `Spinach-main-live` at
the repository root by default, which is where the harness looks for the
reference. The script needs the standard library and `git` on PATH.

WHAT IT DOES, in order. Each step that fails stops the run with exit code 1
and a message that says what to do:

    1. reads the manifest, Validation/corpus/reference_fixes.tsv, and refuses a
       row it cannot read;
    2. refuses if DIR or `DIR.partial` exists. It never writes into an existing
       tree;
    3. checks the overlay against the manifest: every file it lists is there,
       byte for byte, by its git blob id, and no other file is there but the
       licence notice;
    4. clones URL into `DIR.partial`, beside DIR, switches off in the clone
       every attribute that changes a file as git checks it out, and checks out
       the pin on the local branch `reference-2.13-fixes`;
    5. checks each file's status against the pin: the pin does not have a file
       marked A, and has a file marked M with other content;
    6. writes the overlay over the checkout, and stages each file with the blob
       and the mode the manifest gives it;
    7. compares the staged tree with the manifest's `tree` row;
    8. commits it as one commit on the pin, and checks that every file of the
       working tree is, byte for byte, the blob the commit holds for it, and
       that git sees no change;
    9. renames `DIR.partial` to DIR, and prints the pin, the overlay and the
       tree.

Steps 1 to 3 need no network, so a damaged overlay is refused before anything
is downloaded. DIR exists only when its tree is the recorded one. A run that
stops with `DIR.partial` on disk leaves it as it stood, to be read and then
deleted.

WHAT THE CHECK COVERS. A git tree id is a hash of every file's path, mode and
content, and of nothing else, so two equal ids are two equal trees, on any
machine. The commit's id is not checked, because it also hashes who made the
commit and when. The script makes it under the fixed name below, so it runs
where git has no identity configured, and its id differs from that of the
commit the capture ran while its tree does not.

WHAT A READER'S GIT COULD CHANGE. Git can change a file as it checks it out:
it converts line endings under core.autocrlf or the text and eol attributes,
re-encodes under working-tree-encoding, and applies ident and filter. A
reader's own configuration, a global or a system attributes file among it, can
ask for any of these, and the tree would still be the recorded one while the
files on disk were not. So the clone is made with core.autocrlf off, and before
its first checkout the script writes the clone's own $GIT_DIR/info/attributes,
which unsets those attributes for every path and which outranks every other
attributes file (gitattributes(5)). It stays in DIR, so later
checkouts there are covered too. Each overlay file is hashed and staged from
its bytes, with no filter, and after the commit every file of the working tree
is hashed as it is on disk, with no filter, against the blob the commit holds.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

#: The manifest: upstream's repository, the pin, the tree to reach, and the overlay's files.
TABLE = ROOT / 'Validation' / 'corpus' / 'reference_fixes.tsv'

#: Spinach's files that the reference changed or added, each at its path in Spinach's tree.
OVERLAY = ROOT / 'Validation' / 'spinach-overlay'

#: The overlay's one file that is not Spinach's: the notice of Spinach's licence, which is never copied.
NOTICE = 'NOTICE.md'

#: Where the harness looks for the reference.
DEFAULT_DEST = ROOT / 'Spinach-main-live'

#: The local branch the reference is built on. Upstream's last tag before the pin is 2.13.
BRANCH = 'reference-2.13-fixes'

#: Who makes the overlay's commit, as its author and its committer. The tree does not depend on it.
IDENTITY = {
    'GIT_AUTHOR_NAME': 'sync_reference',
    'GIT_AUTHOR_EMAIL': 'sync_reference@example.invalid',
    'GIT_COMMITTER_NAME': 'sync_reference',
    'GIT_COMMITTER_EMAIL': 'sync_reference@example.invalid',
}

#: The clone's own attributes, written before its first checkout: every attribute git reads as it writes a file
#: on checkout, unset for every path. This file outranks every other attributes file, a reader's own among them.
NEUTRAL_ATTRIBUTES = '* -text -eol -working-tree-encoding -ident -filter\n'

#: Variables that would point git at another repository than the one a command names.
REPOSITORY_VARIABLES = (
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_INDEX_FILE',
    'GIT_OBJECT_DIRECTORY',
    'GIT_ALTERNATE_OBJECT_DIRECTORIES',
    'GIT_COMMON_DIR',
    'GIT_NAMESPACE',
)

#: The manifest's columns, in order.
COLUMNS = ('kind', 'value', 'mode', 'status', 'path')

#: A full git object id.
OBJECT_ID = re.compile(r'[0-9a-f]{40}')

#: The git modes a file row may carry, and the permissions the file is given in the checkout.
MODES = {'100644': 0o644, '100755': 0o755}


class Refused(Exception):
    """A step failed. The message says which, and what to do."""


class OverlayFile(NamedTuple):
    """One file of the overlay, as the manifest describes it."""

    path: str
    blob: str
    mode: str
    status: str


class Manifest(NamedTuple):
    """Where upstream is, the pin, the tree to reach, and the overlay's files."""

    source: str
    pin: str
    tree: str
    files: tuple[OverlayFile, ...]


def blob_id(content: bytes) -> str:
    """The id git gives a file of this content: the SHA-1 of a short header and the bytes."""
    return hashlib.sha1(b'blob %d\0' % len(content) + content, usedforsecurity=False).hexdigest()


def path_problem(path: str) -> str | None:
    """Why a manifest path cannot name a file of Spinach's tree, or None when it can."""
    pure = PurePosixPath(path)
    if not pure.parts or str(pure) != path or pure.is_absolute() or '\\' in path:
        return 'is not a relative path of the form a/b/c'
    if any(part == '..' or part.lower() == '.git' for part in pure.parts):
        return 'has a part that is .. or .git'
    return None


def read_manifest(table: Path) -> Manifest:
    """Read the manifest, and refuse a row that is not one of its four kinds as its header describes them."""
    if not table.is_file():
        raise Refused(f'{table} is missing. It ships with the harness: restore it.')

    # A comment or a blank line is not a row
    rows = [
        line for line in table.read_text(encoding='utf-8').splitlines() if line.strip() and not line.startswith('#')
    ]
    if not rows or tuple(rows[0].split('\t')) != COLUMNS:
        raise Refused(f'{table}: the first row must name the columns {", ".join(COLUMNS)}, TAB-separated.')

    single: dict[str, list[str]] = {'source': [], 'pin': [], 'tree': []}
    files: list[OverlayFile] = []
    for row in rows[1:]:
        fields = row.split('\t')
        if len(fields) != len(COLUMNS):
            raise Refused(f'{table}: a row has {len(fields)} TAB-separated fields, not {len(COLUMNS)}: {row!r}')
        kind, value, mode, status, path = fields

        # A source, a pin or a tree row carries its value and nothing else
        if kind in single:
            if (mode, status, path) != ('-', '-', '-'):
                raise Refused(f'{table}: the {kind} row must hold `-` in its mode, status and path fields: {row!r}')
            if kind == 'source' and value in ('', '-'):
                raise Refused(f'{table}: the source row names no repository.')
            if kind != 'source' and not OBJECT_ID.fullmatch(value):
                raise Refused(f'{table}: the {kind} row holds {value!r}, which is not a full git object id.')
            single[kind].append(value)
            continue
        if kind != 'file':
            raise Refused(f'{table}: a row is of kind {kind!r}, which is not source, pin, tree or file.')

        # A file row: its blob, its mode, what it does to the pin, and where it goes
        if not OBJECT_ID.fullmatch(value):
            raise Refused(f'{table}: the row of {path} holds {value!r}, which is not a full git blob id.')
        if mode not in MODES:
            raise Refused(f'{table}: the row of {path} gives mode {mode!r}, and a file row takes {" or ".join(MODES)}.')
        if status not in ('A', 'M'):
            raise Refused(f'{table}: the row of {path} gives status {status!r}, and a file row takes A or M.')
        problem = path_problem(path)
        if problem:
            raise Refused(f'{table}: the path {path!r} {problem}.')
        if path == NOTICE:
            raise Refused(f"{table}: {NOTICE} is the overlay's licence notice, and cannot be a file of Spinach's.")
        files.append(OverlayFile(path, value, mode, status))

    counts = [len(single['source']), len(single['pin']), len(single['tree']), len(files)]
    if counts[:3] != [1, 1, 1] or not files:
        raise Refused(
            f'{table}: it must hold one source, one pin and one tree row and at least one file row, '
            f'and holds {counts[0]}, {counts[1]}, {counts[2]} and {counts[3]}.'
        )
    repeated = sorted(path for path, count in Counter(file.path for file in files).items() if count > 1)
    if repeated:
        raise Refused(f'{table}: these paths have more than one row: {", ".join(repeated)}')
    return Manifest(single['source'][0], single['pin'][0], single['tree'][0], tuple(files))


def overlay_contents(manifest: Manifest, overlay: Path) -> dict[str, bytes]:
    """Each overlay file's bytes, once the overlay holds the listed files, each by its blob id, and no other."""
    if not overlay.is_dir():
        raise Refused(f'{overlay} is missing. It ships with the harness: restore it.')

    # Every file under the overlay, by its path in Spinach's tree
    on_disk = {
        (Path(directory) / name).relative_to(overlay).as_posix()
        for directory, _, names in os.walk(overlay)
        for name in names
    }
    listed = {file.path for file in manifest.files}
    missing = sorted(listed - on_disk)
    if missing:
        raise Refused(
            f'{overlay} lacks files the manifest lists:\n  ' + '\n  '.join(missing) + '\nRestore it as it ships.'
        )
    unlisted = sorted(on_disk - listed - {NOTICE})
    if unlisted:
        raise Refused(
            f'{overlay} holds files the manifest does not list:\n  '
            + '\n  '.join(unlisted)
            + f'\nRemove them: the overlay holds the files the manifest lists and its {NOTICE}, and nothing else.'
        )

    # Byte for byte what the manifest records, every difference reported at once
    contents: dict[str, bytes] = {}
    altered: list[str] = []
    for file in manifest.files:
        contents[file.path] = (overlay / file.path).read_bytes()
        found = blob_id(contents[file.path])
        if found != file.blob:
            altered.append(f'{file.path}: blob {found}, and the manifest records {file.blob}')
    if altered:
        raise Refused(
            'overlay files differ from the content the manifest records:\n  '
            + '\n  '.join(altered)
            + '\nRestore them as they ship: the overlay must be, byte for byte, the files the capture ran.'
        )
    return contents


def git_environment() -> dict[str, str]:
    """The environment every git command here runs in."""
    # A command names its repository with -C, and an inherited variable must not name another
    environment = {name: value for name, value in os.environ.items() if name not in REPOSITORY_VARIABLES}
    environment.update(IDENTITY)
    return environment


def run_git(arguments: list[str], doing: str, stdin: bytes | None = None) -> bytes:
    """Run one git command and return what it printed, or refuse with what git said."""
    try:
        finished = subprocess.run(['git', *arguments], input=stdin, capture_output=True, env=git_environment())
    except FileNotFoundError:
        raise Refused('git is not on PATH. Install git, or load the module that provides it, and run again.') from None
    if finished.returncode != 0:
        said = finished.stderr.decode(errors='replace').strip()
        raise Refused(f'{doing} failed: `git {" ".join(arguments)}` exited {finished.returncode}.\n{said}')
    return finished.stdout


def check_statuses(clone: Path, manifest: Manifest) -> None:
    """Refuse unless each file's status says what the overlay does to the pin."""
    listing = run_git(['-C', str(clone), 'ls-tree', '-r', '-z', '--full-tree', manifest.pin], "Listing the pin's files")

    # Each of the pin's files, by path: its mode and its blob
    at_pin: dict[str, tuple[str, str]] = {}
    for entry in filter(None, listing.split(b'\0')):
        header, _, path = entry.partition(b'\t')
        mode, _, object_id = header.decode().split(' ')
        at_pin[path.decode(errors='surrogateescape')] = (mode, object_id)

    wrong: list[str] = []
    for file in manifest.files:
        found = at_pin.get(file.path)
        if file.status == 'A' and found is not None:
            wrong.append(f'{file.path} is marked A, and the pin has it')
        elif file.status == 'M' and found is None:
            wrong.append(f'{file.path} is marked M, and the pin does not have it')
        elif file.status == 'M' and found == (file.mode, file.blob):
            wrong.append(f'{file.path} is marked M, and the pin has the same file')
    if wrong:
        raise Refused(
            "the manifest's status column does not describe the pin:\n  "
            + '\n  '.join(wrong)
            + '\nCorrect the column: it must say what the overlay does to the pin.'
        )


def stage_overlay(clone: Path, manifest: Manifest, contents: dict[str, bytes]) -> None:
    """Write the overlay over the checkout, and stage each file with the blob and the mode the manifest gives it."""
    doing = 'Staging the overlay'
    for file in manifest.files:
        target = clone.joinpath(*PurePosixPath(file.path).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[file.path])
        os.chmod(target, MODES[file.mode])

    # git hashes each file as the checkout now holds it, with no filter applied, and keeps its content
    paths = ''.join(f'{file.path}\n' for file in manifest.files).encode()
    hashed = run_git(['-C', str(clone), 'hash-object', '-w', '--no-filters', '--stdin-paths'], doing, stdin=paths)
    differ = [
        file.path for file, blob in zip(manifest.files, hashed.decode().split(), strict=True) if blob != file.blob
    ]
    if differ:
        raise Refused(
            f'files written into the checkout do not hash to their blob ids: {", ".join(differ)}. '
            'Check the disk the clone is on.'
        )

    # Staged with the mode the manifest records, whatever mode the file system keeps
    entries = b''.join(f'{file.mode} {file.blob}\t{file.path}\0'.encode() for file in manifest.files)
    run_git(['-C', str(clone), 'update-index', '--add', '-z', '--index-info'], doing, stdin=entries)


def check_working_tree(clone: Path) -> None:
    """Refuse unless every file of the checkout is, byte for byte, the blob its commit holds, and git sees no change."""
    in_clone = ['-C', str(clone)]
    listing = run_git([*in_clone, 'ls-tree', '-r', '-z', '--full-tree', 'HEAD'], "Listing the commit's files")
    entries = [entry.partition(b'\t') for entry in filter(None, listing.split(b'\0'))]

    # Each file as it is on disk, hashed with no filter of git's, against the blob the commit holds for it
    paths = b''.join(path + b'\n' for _, _, path in entries)
    hashed = run_git([*in_clone, 'hash-object', '--no-filters', '--stdin-paths'], 'Hashing the files', stdin=paths)
    mismatched = [
        path.decode(errors='replace')
        for (header, _, path), found in zip(entries, hashed.split(), strict=True)
        if found != header.split(b' ')[2]
    ]
    if mismatched:
        raise Refused(
            f'{len(mismatched)} of the {len(entries)} files in the working tree are not, byte for byte, the blobs '
            f'the commit holds, among them: {", ".join(mismatched[:5])}.\n'
            "Something in git's configuration changed them as they were checked out, such as an attributes file "
            'or a filter. Report this with the files named.'
        )

    # And git, which also compares each file's mode, sees no change
    changed = run_git([*in_clone, 'status', '--porcelain'], 'Checking the working tree').decode().strip()
    if changed:
        raise Refused(f'the working tree differs from the commit:\n{changed}')


def build(url: str, clone: Path, manifest: Manifest, contents: dict[str, bytes]) -> str:
    """Clone URL, write the overlay over the pin and commit it, and return the commit; refuse any other tree."""
    # Without hard links, so that a clone of a local path shares no file with its source;
    # with core.autocrlf off, so that a reader's setting of it does not convert line endings
    print(f"sync_reference: cloning {url} into {clone} (upstream's whole history, several hundred MiB)", flush=True)
    run_git(
        ['clone', '--quiet', '--no-checkout', '--no-hardlinks', '--config', 'core.autocrlf=false', url, str(clone)],
        f'Cloning {url}',
    )
    in_clone = ['-C', str(clone)]

    # Before the first checkout, so that no attribute of the reader's changes a file as git writes it
    attributes_path = run_git(
        [*in_clone, 'rev-parse', '--git-path', 'info/attributes'], "Finding the clone's attributes"
    )
    attributes = clone / attributes_path.decode().strip()
    attributes.parent.mkdir(parents=True, exist_ok=True)
    attributes.write_text(NEUTRAL_ATTRIBUTES, encoding='utf-8')

    # The pin is the one commit the overlay needs
    try:
        run_git([*in_clone, 'rev-parse', '--verify', '--quiet', f'{manifest.pin}^{{commit}}'], 'Looking up the pin')
    except Refused:
        raise Refused(
            f'{url} does not hold the pin, commit {manifest.pin}.\n'
            f"Give --url upstream's repository, {manifest.source}, or a clone that holds that commit."
        ) from None

    # The clone checked nothing out, so this checkout writes the pin's whole tree. -B, because a clone of a
    # reference that is on this branch already has one of its name
    run_git([*in_clone, 'checkout', '--quiet', '-B', BRANCH, manifest.pin], 'Checking out the pin')

    check_statuses(clone, manifest)
    stage_overlay(clone, manifest, contents)

    # The proof: the tree, which depends on the files alone
    tree = run_git([*in_clone, 'write-tree'], 'Writing the staged tree').decode().strip()
    if tree != manifest.tree:
        raise Refused(
            'the overlay on the pin is not the recorded tree.\n'
            f'  built:    {tree}\n'
            f'  recorded: {manifest.tree}\n'
            "The manifest's file rows, its pin or its tree row do not describe the reference. Restore the manifest "
            'and the overlay as they ship; if they are as shipped, report this with the two ids.'
        )

    # One commit of the whole overlay, so that the checkout is clean and `git show` lists what the overlay changed
    message = (
        f"Write the capture's overlay over upstream's {manifest.pin[:12]}\n\n"
        f"The {len(manifest.files)} files of Spinach's that the published tables were captured with,\n"
        "from the harness's Validation/spinach-overlay/, as its\n"
        'Validation/corpus/reference_fixes.tsv lists them. Made by scripts/sync_reference.py.\n'
    )
    run_git([*in_clone, 'commit', '--quiet', '--no-verify', '--no-gpg-sign', '-m', message], 'Committing the overlay')

    # The commit has the recorded tree, and every file on disk is the commit's
    committed = run_git([*in_clone, 'rev-parse', 'HEAD^{tree}'], 'Reading the committed tree').decode().strip()
    if committed != manifest.tree:
        raise Refused(f'the commit holds tree {committed}, not the recorded {manifest.tree}.')
    check_working_tree(clone)
    return run_git([*in_clone, 'rev-parse', 'HEAD'], 'Reading the commit').decode().strip()


def shown(path: Path) -> str:
    """A path as a reader of this repository would type it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main(argv: list[str]) -> int:
    """Build the reference at --dest from --url; return 0 when its tree is the recorded one, and 1 otherwise."""
    parser = argparse.ArgumentParser(
        description='Rebuild the MATLAB reference the published tables were captured with.'
    )
    parser.add_argument('--url', help="the repository to clone (default: the manifest's source, upstream's)")
    parser.add_argument('--dest', default=str(DEFAULT_DEST), help='the directory to build, which must not exist')
    arguments = parser.parse_args(argv)

    dest = Path(arguments.dest).absolute()
    try:
        if not dest.name:
            raise Refused(f'--dest {arguments.dest} names no directory to create.')
        partial = dest.with_name(dest.name + '.partial')
        manifest = read_manifest(TABLE)

        # Never into an existing tree: the reader's reference may hold work, or a run in progress
        for path in (dest, partial):
            if path.exists() or path.is_symlink():
                raise Refused(
                    f'{path} exists, and this script never writes into an existing tree.\n'
                    'Move it away or delete it yourself, or name another directory with --dest.'
                )

        # Checked before anything is downloaded
        contents = overlay_contents(manifest, OVERLAY)

        try:
            commit = build(arguments.url or manifest.source, partial, manifest, contents)
        except (Refused, OSError) as failure:
            if not partial.exists():
                raise
            raise Refused(
                f'{failure}\n{partial} is left as it stood. Read it if that helps, and delete it before the next run.'
            ) from None

        # Only a verified tree takes the name the harness reads
        partial.rename(dest)
    except (Refused, OSError) as failure:
        print(f'sync_reference: REFUSED: {failure}', file=sys.stderr)
        return 1

    added = sum(1 for file in manifest.files if file.status == 'A')
    print(f'sync_reference: built {dest} on branch {BRANCH}')
    print(f'  pin      {manifest.pin}')
    print(
        f'  overlay  {len(manifest.files)} files from {shown(OVERLAY)} '
        f'({len(manifest.files) - added} changed, {added} added)'
    )
    print(f'  tree     {manifest.tree}  as recorded in {shown(TABLE)}')
    print(f'  commit   {commit}  (its id depends on when it was made; the tree does not)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
