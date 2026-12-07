"""The Zenodo deposit's builder: the upload set, its members, the one text rule, and every refusal.

`scripts/make_zenodo_tree.py` copies a run's captures, figures and terminal
output into a flat folder of files to upload to Zenodo. These tests build small
synthetic runs under pytest's `tmp_path`, each a git repository with a roster,
its sources and its comparison tables committed and the run's output beside
them, and call the builder's `build()`, `verify()` and `main()` in this process.
Nothing here reads this repository's own run. The one file taken from it is the
licence's legal code, which the builder checks by its hash.

Each test states a property of the deposit that holds however the builder is
written, and checks it from outside: by listing the folder, hashing its files
with hashlib, reading the archives with zipfile, and comparing the run's files
before and after.

  * a final build is a flat set of regular files, within Zenodo's limits of 100
    files and 50,000,000,000 bytes, whose MD5SUMS and SHA256SUMS hold;
  * each archive holds exactly the files its entries of the content table take,
    each at its path in the repository, and nothing of an entry that is off;
    MANIFEST.tsv gives each member's size and sha256 as the archive holds it;
  * the run's files keep every byte and every mtime;
  * two builds of the same files are byte for byte the same, whatever the
    files' mtimes;
  * in a text member, and only there, the repository's path, however the run
    spelled it, is written `<REPOSITORY>` wherever it ends, and no other byte
    changes; a binary member is deposited byte for byte or the build refuses;
    the README states the rule;
  * a build refuses, a draft's included, on a private name left after the
    rewrite, and on a text member that holds the token already, which it names
    as that and not as a name, and leaves its destination as it was;
  * a final build refuses on a stale capture, on a hidden file, a link or a
    file its pattern does not take in a source folder, on tables that differ
    from the commit, and on a repository it cannot cite, all of which a draft
    reports instead, under a first line that marks it, and is built;
  * a build refuses, a draft's included, when a member or a table changes
    after the build read it, even where the member's `stat` goes on showing
    what was read, as some network filesystems show another node's write;
  * a build refuses more files or more bytes than Zenodo takes, a destination
    outside Zenodo/ and tmp/, a destination holding a file its last build did
    not list, and a deposit file changed by hand, a checksum file's digest or
    order among them, unless forced;
  * `--verify` finds a flipped byte, in any file or inside an archive's member,
    a file every deposit holds missing from it and from its checksum files,
    and a licence that is not the legal code;
  * in a clone of the harness that ran the corpus, the command line builds a
    final deposit of that run, citing both repositories' HEADs at their
    remotes; refuses a final build when the clone differs from its HEAD under
    what the build reads, which a draft names; and refuses a record's own
    archives unzipped in the clone, a draft's included, since their text holds
    the token. In the repository the harness is exported from it offers
    `--verify` alone.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import getpass
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from _paths import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))

import make_zenodo_tree as mzt  # noqa: E402

# Zenodo's limits on one record, as its documentation gives them
ZENODO_FILE_LIMIT = 100
ZENODO_BYTE_LIMIT = 50_000_000_000

# What the repository's path becomes in a text member
TOKEN = b'<REPOSITORY>'

# The two checksum files of a deposit, which list the other files
SUMS = ('MD5SUMS', 'SHA256SUMS')

# The reserved key of a capture: the source it was made from, its sha256, and when
PROVENANCE = 'spintropy_provenance'

# The synthetic run's roster: two examples of one family. The GPU arm ran the first; the
# CPU arm's Python figure of the second is in a subfolder, as some examples draw theirs
EXAMPLES = ('family/alpha.py', 'family/beta.py')
GPU_EXAMPLES = ('family/alpha.py',)
NESTED_FIGURES = ('family/beta.py',)

# When every capture was taken, and the date each arm's table was built after it
CAPTURED_UTC = '2026-06-01T12:00:00Z'
TABLE_BUILT = '2026-06-02'

# A name the caller passes as private, which the deposit's text may not carry
PRIVATE_NAME = 'confidential-name'

# A home directory, joined at run time so that this file's own text names none
PLANTED_HOME = '/'.join(('', 'home', 'someone', 'notes'))

# A folder of the run's output that no entry of the content table names, such as its logs
LOGS = 'Validation/run-logs'

# Variables that would point git at another repository than a fixture's
GIT_LOCATION_VARIABLES = ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY', 'GIT_COMMON_DIR')

# The signature every PNG opens with
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'

# One day, in nanoseconds
DAY_NS = 86_400 * 10**9


@dataclasses.dataclass(frozen=True)
class Tree:
    """A synthetic run: the repository that holds it, and the commit a build pairs its files with."""

    root: Path
    commit: str

    @property
    def deposit(self) -> Path:
        """The folder a deposit is built into."""
        return self.root / 'Zenodo'

    def request(self, mode: str = 'final', **changes: object) -> mzt.Request:
        """A build of this run into Zenodo/, citing two stand-in repositories, with the changes given."""
        request = mzt.Request(
            root=self.root,
            source=self.commit,
            destination=self.deposit,
            mode=mode,
            private_reference=re.compile(re.escape(PRIVATE_NAME)),
            harness=mzt.Citation('harness repository', 'a' * 40, 'https://example.org/harness.git'),
            package=mzt.Citation('package', 'b' * 40, 'https://example.org/package.git'),
            readme=f'{mzt.DOI_LINE} {mzt.DOI_PLACEHOLDER}\n',
        )
        return dataclasses.replace(request, **changes)


def capture_key(example: str) -> str:
    """An example's capture key: its roster path without `.py`, each `/` written `__`."""
    return example[: -len('.py')].replace('/', '__')


def run_git(root: Path, *arguments: str) -> str:
    """Run git in a fixture's repository, with an identity of its own and no variable naming another repository."""
    environment = {name: value for name, value in os.environ.items() if name not in GIT_LOCATION_VARIABLES}
    identity = ['-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.org', '-c', 'commit.gpgsign=false']
    completed = subprocess.run(
        ['git', *identity, *arguments], cwd=root, env=environment, check=True, capture_output=True, text=True
    )
    return completed.stdout


def write_bytes(path: Path, data: bytes) -> None:
    """Write a file, making its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def python_source(example: str) -> str:
    """The Python source of a stand-in example."""
    return f'"""A stand-in example, {example}."""\n\nresult = [0.0, 1.0, 2.0]\n'


def matlab_source(example: str) -> str:
    """The MATLAB copy of a stand-in example."""
    return f'% A stand-in example, {example}\nresult=[0 1 2];\n'


def provenance_block(source_path: str, source_text: str) -> str:
    """A capture's provenance, as the capture hooks write it: the source, its sha256, and when it was taken."""
    digest = hashlib.sha256(source_text.encode('utf-8')).hexdigest()
    return f'schema=1\nsource_path={source_path}\nsource_sha256={digest}\ncaptured_utc={CAPTURED_UTC}\n'


def python_block(example: str) -> str:
    """The provenance of an example's Python capture: a path relative to the repository."""
    return provenance_block(f'src/spintropy/examples/{example}', python_source(example))


def matlab_block(example: str) -> str:
    """The provenance of an example's MATLAB capture: the path of the copy it ran, in a job's scratch."""
    return provenance_block(f'/local/scratch.42/run-42/examples/{example[: -len(".py")]}.m', matlab_source(example))


def write_npz(path: Path, block: str, **extra: np.ndarray) -> None:
    """A Python capture, as the capture hook writes one: compressed, an array and the provenance block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, result=np.arange(3.0), **extra, **{PROVENANCE: np.array(block)})


def write_mat(path: Path, block: str) -> None:
    """A MATLAB capture, as `save -v7.3` writes one: an HDF5 file behind a MAT header, a double and a char dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)

    # The datasets, each with the class MATLAB gives it; the text as one code point a row
    with h5py.File(path, 'w', userblock_size=512) as handle:
        handle['result'] = np.arange(3.0).reshape(3, 1)
        handle['result'].attrs['MATLAB_class'] = np.bytes_(b'double')
        handle[PROVENANCE] = np.array([[ord(character)] for character in block], dtype=np.uint16)
        handle[PROVENANCE].attrs['MATLAB_class'] = np.bytes_(b'char')
        handle[PROVENANCE].attrs['MATLAB_int_decode'] = np.int32(2)

    # The MAT header in the first 128 bytes of the user block: its text, the subsystem offset, version and byte order
    header = b'MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Mon Jun  1 12:00:00 2026 HDF5 schema 1.00 .'
    with path.open('r+b') as handle:
        handle.write(header.ljust(116, b' ') + bytes(8) + b'\x00\x02' + b'IM')


def png_chunk(kind: bytes, body: bytes) -> bytes:
    """One PNG chunk: its length, its type, its body and its CRC."""
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def png_bytes(texts: dict[str, str] | None = None, trailing: bytes = b'') -> bytes:
    """A one-pixel PNG: the plotting library's text chunk and one for each key given, then bytes after its end."""
    header = struct.pack('>IIBBBBB', 1, 1, 8, 0, 0, 0, 0)
    chunks = [png_chunk(b'IHDR', header)]
    for key, value in {'Software': 'a plotting library', **(texts or {})}.items():
        chunks.append(png_chunk(b'tEXt', key.encode('latin-1') + b'\0' + value.encode('latin-1')))
    chunks += [png_chunk(b'IDAT', zlib.compress(b'\0\0')), png_chunk(b'IEND', b'')]
    return PNG_SIGNATURE + b''.join(chunks) + trailing


def python_text(root: Path, example: str) -> bytes:
    """A Python run's terminal output: the repository's path in a warning, at a line's end and in a traceback.

    It also holds a job's scratch path, a carriage return and a character
    beyond ASCII, none of which the rule touches.
    """
    return (
        f'Running {example}\r\n'
        f'{root}/src/spintropy/kernel/stand_in.py:3: a stand-in warning\n'
        f'working directory {root}\n'
        'scratch location: /local/scratch.42/run-42/cache\n'
        '12 µs a step\n'
        f'  File "{root}/lib/stand_in.txt", line 7\n'
    ).encode('utf-8')


def matlab_text(root: Path, example: str) -> bytes:
    """A MATLAB run's terminal output: one line naming a folder of the repository by its absolute path."""
    return f'{example}: functions answered by {root}/scripts/shim, and by nothing else\n'.encode('utf-8')


def parity_table(verdicts: dict[str, str]) -> str:
    """A comparison table: each example's verdict."""
    return 'example\tverdict\n' + ''.join(f'{example}\t{verdict}\n' for example, verdict in verdicts.items())


def write_arm(root: Path, arm: str, examples: tuple[str, ...]) -> None:
    """One arm's output: each example's two captures, two figures and their composite, and two terminal outputs."""
    output = root / arm
    for example in examples:
        key = capture_key(example)
        write_npz(output / 'python-data' / f'{key}.npz', python_block(example))
        write_mat(output / 'matlab-data' / f'{key}.mat', matlab_block(example))

        # The figures, the Python one in a subfolder for an example that draws it there
        figure = f'{key}_fig1.png'
        python_plots = output / 'python-plots'
        if arm == 'Validation' and example in NESTED_FIGURES:
            python_plots = python_plots / 'subfolder'
        for folder in (python_plots, output / 'matlab-plots', output / 'figureComparison'):
            write_bytes(folder / figure, png_bytes())

        # The terminal output of each side
        write_bytes(output / 'python-text' / f'{key}.txt', python_text(root, example))
        write_bytes(output / 'matlab-text' / f'{key}.txt', matlab_text(root, example))


def make_tree(base: Path) -> Tree:
    """A synthetic run under base: committed roster, sources and tables; the run's output beside them; Zenodo/."""
    root = base / 'harness'

    # What a build pairs the run's files with, at the commit
    gpu_verdicts = {example: 'MISSING(python+matlab)' for example in EXAMPLES}
    gpu_verdicts.update({example: 'IDENTICAL' for example in GPU_EXAMPLES})
    committed = {
        'Validation/corpus/roster.txt': ''.join(f'{example}\t{example}\n' for example in EXAMPLES),
        'Validation/parity_comparison.tsv': parity_table({example: 'IDENTICAL' for example in EXAMPLES}),
        'Validation/parity_comparison.built': f'{TABLE_BUILT}\n',
        'ValidationGPU/parity_comparison.tsv': parity_table(gpu_verdicts),
        'ValidationGPU/parity_comparison.built': f'{TABLE_BUILT}\n',
    }
    for example in EXAMPLES:
        committed[f'src/spintropy/examples/{example}'] = python_source(example)
        committed[f'Validation/matlab-examples/{example[: -len(".py")]}.m'] = matlab_source(example)
    for path, text in committed.items():
        write_bytes(root / path, text.encode('utf-8'))

    # The licence's legal code, which the builder takes from the repository and checks by its hash
    write_bytes(root / mzt.LEGAL_CODE, (ROOT / mzt.LEGAL_CODE).read_bytes())

    # One commit of all of it
    run_git(root, 'init', '-q')
    run_git(root, 'add', '--', *committed, mzt.LEGAL_CODE)
    run_git(root, 'commit', '-q', '-m', 'the synthetic run')
    commit = run_git(root, 'rev-parse', 'HEAD').strip()

    # The run's output on both arms, which is not committed
    write_arm(root, 'Validation', EXAMPLES)
    write_arm(root, 'ValidationGPU', GPU_EXAMPLES)

    # A file in the folder of each entry that is off, and the run's logs, none of which may be deposited
    for content in mzt.CONTENTS:
        if not content.deposited:
            name = content.pattern.rsplit('/', 1)[-1].replace('*', 'stand-in')
            write_bytes(root / content.source / name, png_bytes())
    write_bytes(root / LOGS / 'sweep.log', b'a line of the run log\n')

    # The destination, which a build never makes
    (root / 'Zenodo').mkdir()
    return Tree(root, commit)


def builder_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment the builder's job guard passes, holding no variable that names another git repository.

    Where `sbatch` is on PATH, the guard refuses unless SLURM_JOB_ID and
    SPINTROPY_JOB_SCRIPT are both set, for the gigabytes a real run holds.
    These runs are a few kilobytes, so both are set here.
    """
    for name in GIT_LOCATION_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SLURM_JOB_ID', os.environ.get('SLURM_JOB_ID') or '1')
    monkeypatch.setenv('SPINTROPY_JOB_SCRIPT', 'a test')


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    """A synthetic run, in the builder's environment."""
    builder_environment(monkeypatch)
    return make_tree(tmp_path)


def entries(folder: Path) -> dict[str, tuple[str, bytes]]:
    """Every entry of a folder, by name: a regular file's bytes, a link's target, or the kind of anything else."""
    found: dict[str, tuple[str, bytes]] = {}
    for entry in os.scandir(folder):
        if entry.is_symlink():
            found[entry.name] = ('link', os.readlink(entry.path).encode('utf-8'))
        elif entry.is_file():
            found[entry.name] = ('file', Path(entry.path).read_bytes())
        elif entry.is_dir():
            found[entry.name] = ('folder', b'')
        else:
            found[entry.name] = ('other', b'')
    return found


def built(request: mzt.Request) -> None:
    """Build, and fail with the builder's reasons if it refused."""
    failures = mzt.build(request)
    assert failures == [], failures


def refused(request: mzt.Request, before: dict[str, tuple[str, bytes]]) -> list[str]:
    """Build, and require a refusal that left the destination exactly as it was."""
    failures = mzt.build(request)
    assert failures, 'the build was made'
    assert entries(request.destination) == before, 'a refused build changed its destination'
    return failures


def run_files(root: Path) -> dict[str, tuple[str, int]]:
    """The sha256 and mtime of every file of the run's output and of the committed sources."""
    found = {}
    for top in ('Validation', 'ValidationGPU', 'src'):
        for path in sorted((root / top).rglob('*')):
            if path.is_file():
                found[path.relative_to(root).as_posix()] = (
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    path.stat().st_mtime_ns,
                )
    return found


def archived(deposit: Path) -> dict[str, dict[str, bytes]]:
    """Each archive of a deposit, as member name -> the member's bytes."""
    found = {}
    for path in sorted(deposit.glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            found[path.name] = {name: archive.read(name) for name in archive.namelist()}
    return found


def expected_members(root: Path) -> dict[str, set[str]]:
    """What each archive must hold, from the content table and the folders alone.

    Every regular file of a deposited entry's folder whose name its pattern
    matches, in subfolders when the pattern begins `**/`, by its path relative
    to the repository; never a hidden file or a link.
    """
    expected: dict[str, set[str]] = {}
    for content in mzt.CONTENTS:
        if not content.deposited:
            continue
        held = expected.setdefault(content.archive, set())
        source = root / content.source
        names = content.pattern.rsplit('/', 1)[-1]
        candidates = source.rglob('*') if content.pattern.startswith('**/') else source.iterdir()
        for path in candidates:
            hidden = any(part.startswith('.') for part in path.relative_to(source).parts)
            if path.is_file() and not path.is_symlink() and not hidden and fnmatch.fnmatchcase(path.name, names):
                held.add(path.relative_to(root).as_posix())
    return expected


def content_of(member: str) -> mzt.Content:
    """The deposited entry of the content table whose folder holds a member."""
    for content in mzt.CONTENTS:
        if content.deposited and member.startswith(f'{content.source}/'):
            return content
    raise AssertionError(f'{member} is in no deposited entry of the content table')


def readme_of(deposit: Path) -> str:
    """A deposit's README."""
    return (deposit / 'README.md').read_text(encoding='utf-8')


def first_stored_member(deposit: Path) -> tuple[Path, zipfile.ZipInfo]:
    """The first member, of the first archive in name order, that is stored as it is and holds bytes."""
    for path in sorted(deposit.glob('*.zip')):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.compress_type == zipfile.ZIP_STORED and info.file_size > 0:
                    return path, info
    raise AssertionError(f'{deposit} holds no stored member with bytes')


def flip_one_byte(path: Path, offset: int) -> None:
    """Change one bit of the byte at an offset of a file."""
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


# ---------------------------------------------------------------- the upload set ---


def test_a_final_build_is_a_flat_set_of_files_within_the_limits_whose_checksums_hold(tree: Tree) -> None:
    built(tree.request())
    found = entries(tree.deposit)

    # Regular files side by side, none hidden: what a record's file list holds
    assert {kind for kind, _ in found.values()} == {'file'}, found.keys()
    assert [name for name in found if name.startswith('.')] == []
    assert len(found) <= ZENODO_FILE_LIMIT
    assert sum(len(data) for _, data in found.values()) <= ZENODO_BYTE_LIMIT

    # The record's description and the legal code of its licence, as published
    assert 'README.md' in found
    assert found['LICENSE'] == ('file', (ROOT / mzt.LEGAL_CODE).read_bytes())

    # Each checksum file covers every file but the two, each with the digest hashlib gives it
    for sums, algorithm in (('MD5SUMS', hashlib.md5), ('SHA256SUMS', hashlib.sha256)):
        listed = {}
        for line in found[sums][1].decode('utf-8').splitlines():
            digest, separator, name = line.partition('  ')
            assert separator, f'{sums}: {line!r} is not `<digest>  <name>`'
            listed[name] = digest
        assert set(found) - set(SUMS) <= set(listed) <= set(found)
        for name, digest in listed.items():
            assert digest == algorithm(found[name][1]).hexdigest(), f'{sums}: {name}'

    # The builder's own check agrees: a whole final deposit
    assert mzt.verify(tree.deposit) == 0


def test_each_archive_holds_the_files_its_entries_take_at_their_paths_and_nothing_else(tree: Tree) -> None:
    built(tree.request())
    archives = archived(tree.deposit)
    expected = expected_members(tree.root)

    # The archives are the ones the deposited entries name, each holding exactly its entries' files
    assert {archive: set(held) for archive, held in archives.items()} == expected
    every_member = {member for held in archives.values() for member in held}
    assert 'Validation/python-plots/subfolder/family__beta_fig1.png' in every_member

    # Nothing of an entry that is off, and nothing of a folder no entry names
    for content in mzt.CONTENTS:
        if not content.deposited:
            assert [member for member in every_member if member.startswith(f'{content.source}/')] == []
    assert [member for member in every_member if member.startswith(f'{LOGS}/')] == []

    # MANIFEST.tsv lists every member once, with the size and sha256 of the bytes its archive holds
    lines = (tree.deposit / 'MANIFEST.tsv').read_text(encoding='utf-8').splitlines()
    header = lines[0].split('\t')
    rows = [dict(zip(header, line.split('\t'), strict=True)) for line in lines[1:]]
    assert sorted((row['archive'], row['member']) for row in rows) == sorted(
        (archive, member) for archive, held in archives.items() for member in held
    )
    for row in rows:
        data = archives[row['archive']][row['member']]
        assert int(row['bytes']) == len(data), row['member']
        assert row['sha256'] == hashlib.sha256(data).hexdigest(), row['member']

    # The README names each entry that is off, with its reason
    readme = readme_of(tree.deposit)
    for content in mzt.CONTENTS:
        if not content.deposited:
            assert content.reason in readme


def test_the_runs_files_keep_every_byte_and_every_mtime(tree: Tree) -> None:
    before = run_files(tree.root)

    # A final build, a draft over it, a refused build and a verification
    built(tree.request())
    built(tree.request(mode='draft'))
    assert mzt.build(tree.request(destination=tree.root / 'elsewhere'))
    assert mzt.verify(tree.deposit) == 3
    assert run_files(tree.root) == before


def test_two_builds_of_the_same_files_are_byte_for_byte_the_same(tree: Tree) -> None:
    first = tree.root / 'tmp' / 'first'
    second = tree.root / 'tmp' / 'second'
    first.mkdir(parents=True)
    second.mkdir()
    built(tree.request(destination=first))

    # Every file of the run a day older: the deposit is a function of the files' bytes, not of their times
    for path in [*(tree.root / 'Validation').rglob('*'), *(tree.root / 'ValidationGPU').rglob('*')]:
        if path.is_file():
            status = path.stat()
            os.utime(path, ns=(status.st_atime_ns - DAY_NS, status.st_mtime_ns - DAY_NS))
    built(tree.request(destination=second))
    assert entries(first) == entries(second)

    # A build over a whole deposit gives the same files again
    built(tree.request(destination=first))
    assert entries(first) == entries(second)


# ------------------------------------------------------------- the one text rule ---


def test_a_text_member_has_the_repository_path_written_as_the_token_and_nothing_else_changed(tree: Tree) -> None:
    built(tree.request())
    root = str(tree.root).encode('utf-8')

    # Every text member is its file with each occurrence of the path, all of them at the path's end, as the token
    rewritten = 0
    for held in archived(tree.deposit).values():
        for member, data in held.items():
            source = (tree.root / member).read_bytes()
            if content_of(member).kind == 'text':
                assert root in source, member
                assert data == source.replace(root, TOKEN), member
                rewritten += 1
            else:
                assert data == source, member
    assert rewritten == 2 * len(EXAMPLES) + 2 * len(GPU_EXAMPLES)

    # The README states the rule: the absolute path, and the token it is written as
    readme = readme_of(tree.deposit)
    paragraphs = [' '.join(paragraph.split()) for paragraph in readme.split('\n\n')]
    assert [paragraph for paragraph in paragraphs if TOKEN.decode() in paragraph and 'absolute path' in paragraph]
    assert str(tree.root) not in readme


def test_the_path_is_written_as_the_token_however_the_run_spelled_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder_environment(monkeypatch)

    # The repository reached through a link, and a text that names it both ways
    real = make_tree(tmp_path / 'real')
    (tmp_path / 'link').symlink_to(tmp_path / 'real', target_is_directory=True)
    linked = dataclasses.replace(real, root=tmp_path / 'link' / 'harness')
    text = real.root / 'Validation' / 'python-text' / 'family__alpha.txt'
    with text.open('ab') as handle:
        handle.write(f'the same file through the link: {linked.root}/lib/stand_in.txt\n'.encode('utf-8'))
    source = text.read_bytes()

    # Built through the link, the member holds neither spelling
    built(linked.request())
    held = archived(real.deposit)[content_of('Validation/python-text/x.txt').archive]
    member = held['Validation/python-text/family__alpha.txt']
    assert member == source.replace(str(real.root).encode('utf-8'), TOKEN).replace(
        str(linked.root).encode('utf-8'), TOKEN
    )


@pytest.mark.parametrize('carrier', ['an array of a capture', 'the bytes after a figure ends'])
def test_a_binary_member_that_holds_the_path_is_deposited_as_it_is_or_refused(tree: Tree, carrier: str) -> None:
    root = str(tree.root).encode('utf-8')

    # The path in a capture stored without compression, or after a figure's last chunk
    if carrier == 'an array of a capture':
        member = 'Validation/python-data/family__alpha.npz'
        array = np.frombuffer(root + b'/stand-in', dtype=np.uint8)
        np.savez(tree.root / member, result=array, **{PROVENANCE: np.array(python_block('family/alpha.py'))})
    else:
        member = 'Validation/matlab-plots/family__alpha_fig1.png'
        write_bytes(tree.root / member, png_bytes(trailing=root + b'/stand-in'))
    source = (tree.root / member).read_bytes()
    assert root in source

    # Never rewritten: a deposit holds it byte for byte, or there is no deposit
    if mzt.build(tree.request()):
        assert entries(tree.deposit) == {}
    else:
        assert archived(tree.deposit)[content_of(member).archive][member] == source


# --------------------------------------------------------------------- refusals ---


def plant_in_text(text: str) -> Callable[[Tree], None]:
    """A planting: one more line, holding the text, in a Python run's terminal output."""

    def plant(tree: Tree) -> None:
        with (tree.root / 'Validation' / 'python-text' / 'family__alpha.txt').open('ab') as handle:
            handle.write(f'a later line: {text}\n'.encode('utf-8'))

    return plant


def plant_continued_path(tree: Tree) -> None:
    """The repository's path continued as a longer name, which the rule does not touch."""
    plant_in_text(f'{tree.root}-contrast/notes')(tree)


def plant_login(tree: Tree) -> None:
    """The builder's login, as a folder in a path."""
    if getpass.getuser() == 'root':
        pytest.skip('the login is root, which every MATLAB scratch path names, so the builder does not search for it')
    plant_in_text(f'/scratch/{getpass.getuser()}/notes')(tree)


def plant_in_figure(tree: Tree) -> None:
    """A home directory in a text chunk of a figure."""
    write_bytes(
        tree.root / 'Validation' / 'python-plots' / 'family__alpha_fig1.png', png_bytes({'Comment': PLANTED_HOME})
    )


def plant_in_capture(tree: Tree) -> None:
    """A home directory in a string array of a capture."""
    write_npz(
        tree.root / 'Validation' / 'python-data' / 'family__alpha.npz',
        python_block('family/alpha.py'),
        note=np.array(PLANTED_HOME),
    )


def plant_in_name(tree: Tree) -> None:
    """The caller's private name in the name of a member."""
    write_bytes(tree.root / 'Validation' / 'python-text' / f'{PRIVATE_NAME}.txt', b'a stand-in line\n')


PLANTINGS: dict[str, Callable[[Tree], None]] = {
    'a home directory in a text member': plant_in_text(PLANTED_HOME),
    "the repository's path continued as a longer name": plant_continued_path,
    "the caller's private name in a text member": plant_in_text(PRIVATE_NAME),
    "the login as a folder of a text member's path": plant_login,
    "a home directory in a figure's text chunk": plant_in_figure,
    "a home directory in a capture's string array": plant_in_capture,
    "the caller's private name in a member's name": plant_in_name,
}


@pytest.mark.parametrize('mode', ['final', 'draft'])
@pytest.mark.parametrize('planting', PLANTINGS)
def test_a_private_name_left_after_the_rewrite_refuses_the_build(tree: Tree, planting: str, mode: str) -> None:
    built(tree.request())
    before = entries(tree.deposit)
    PLANTINGS[planting](tree)
    refused(tree.request(mode=mode), before)


def test_a_stale_capture_refuses_a_final_build_and_a_draft_reports_it(tree: Tree) -> None:
    built(tree.request())
    before = entries(tree.deposit)

    # The example's source is committed again after its captures were taken
    example = 'src/spintropy/examples/family/alpha.py'
    (tree.root / example).write_text(python_source('family/alpha.py') + '# a later line\n', encoding='utf-8')
    run_git(tree.root, 'commit', '-q', '-m', 'a later source', '--', example)
    later = dataclasses.replace(tree, commit=run_git(tree.root, 'rev-parse', 'HEAD').strip())
    refused(later.request(), before)

    # A draft is built, its first line marking it, and names the capture
    built(later.request(mode='draft'))
    readme = readme_of(tree.deposit)
    assert 'DRAFT' in readme.splitlines()[0] and 'NOT FOR UPLOAD' in readme.splitlines()[0]
    assert capture_key('family/alpha.py') in readme
    assert mzt.verify(tree.deposit) == 3


def test_a_rewritten_source_paired_in_the_table_is_not_stale_and_a_later_edit_is(tree: Tree) -> None:
    built(tree.request())
    before = entries(tree.deposit)

    # The example is rewritten after its captures, and the table pairs the two texts
    example = 'src/spintropy/examples/family/alpha.py'
    earlier = python_source('family/alpha.py')
    rewritten = earlier + '# a later line\n'
    (tree.root / example).write_text(rewritten, encoding='utf-8')
    table = tree.root / mzt.REFORMATTED
    hashes = [hashlib.sha256(text.encode('utf-8')).hexdigest() for text in (earlier, rewritten)]
    table.write_text(
        'example\tcaptured_sha256\tcommitted_sha256\tdifference\n'
        + f'family/alpha.py\t{hashes[0]}\t{hashes[1]}\ta comment\n',
        encoding='utf-8',
    )
    run_git(tree.root, 'add', '--', example, mzt.REFORMATTED)
    run_git(tree.root, 'commit', '-q', '-m', 'a rewritten source and its pair')
    paired = dataclasses.replace(tree, commit=run_git(tree.root, 'rev-parse', 'HEAD').strip())
    built(paired.request())
    assert 'DRAFT' not in readme_of(tree.deposit).splitlines()[0]
    assert mzt.REFORMATTED in readme_of(tree.deposit)
    after = entries(tree.deposit)

    # A further edit is in no pair, so the capture is stale again
    (tree.root / example).write_text(rewritten + '# and another\n', encoding='utf-8')
    run_git(tree.root, 'commit', '-q', '-m', 'a still later source', '--', example)
    later = dataclasses.replace(tree, commit=run_git(tree.root, 'rev-parse', 'HEAD').strip())
    refused(later.request(), after)
    assert before != after


def test_a_draft_says_so_on_its_first_line_and_a_final_deposit_does_not(tree: Tree) -> None:
    built(tree.request())
    assert 'DRAFT' not in readme_of(tree.deposit).splitlines()[0]
    assert mzt.verify(tree.deposit) == 0
    assert mzt.main(['--verify', str(tree.deposit)]) == 0

    built(tree.request(mode='draft'))
    first_line = readme_of(tree.deposit).splitlines()[0]
    assert 'DRAFT' in first_line and 'NOT FOR UPLOAD' in first_line
    assert mzt.verify(tree.deposit) == 3
    assert mzt.main(['--verify', str(tree.deposit)]) == 3


@pytest.mark.parametrize('stray', ['.hidden.txt', 'notes.md', 'linked.txt'])
def test_a_stray_in_a_source_folder_refuses_a_final_build_and_a_draft_leaves_it_out(tree: Tree, stray: str) -> None:
    # A hidden file, a file the folder's pattern does not take, or a link to a file the run left
    folder = tree.root / 'Validation' / 'python-text'
    if stray == 'linked.txt':
        (folder / stray).symlink_to(folder / f'{capture_key(EXAMPLES[0])}.txt')
    else:
        write_bytes(folder / stray, b'a stray line\n')
    refused(tree.request(), {})

    # A draft holds what a final build would, without the stray, and names it
    built(tree.request(mode='draft'))
    archives = archived(tree.deposit)
    assert {archive: set(held) for archive, held in archives.items()} == expected_members(tree.root)
    assert f'Validation/python-text/{stray}' not in {member for held in archives.values() for member in held}
    assert stray in readme_of(tree.deposit)


@pytest.mark.parametrize('force', [False, True], ids=['unforced', 'forced'])
@pytest.mark.parametrize('name', ['notes.txt', '.DS_Store'])
@pytest.mark.parametrize('deposit', ['after a build', 'in an empty folder'])
def test_a_file_the_last_build_did_not_list_refuses_the_next_and_stays(
    tree: Tree, deposit: str, name: str, force: bool
) -> None:
    if deposit == 'after a build':
        built(tree.request())
    write_bytes(tree.deposit / name, b'a file someone else put here\n')
    before = entries(tree.deposit)
    refused(tree.request(force=force), before)
    refused(tree.request(mode='draft', force=force), before)
    if deposit == 'after a build':
        assert mzt.verify(tree.deposit) == 1


def change_a_digest(path: Path) -> None:
    """Change the last hex digit of a checksum file's first digest."""
    lines = path.read_text(encoding='utf-8').splitlines()
    digest, separator, name = lines[0].partition('  ')
    lines[0] = f'{digest[:-1]}{"1" if digest[-1] == "0" else "0"}{separator}{name}'
    path.write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')


def reverse_the_lines(path: Path) -> None:
    """Write a checksum file's lines in the opposite order."""
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(''.join(f'{line}\n' for line in reversed(lines)), encoding='utf-8')


# Each hand edit of a deposit: what it changes, and the change
HAND_EDITS: dict[str, tuple[str, Callable[[Path], None]]] = {
    'a byte of README.md': ('README.md', lambda path: flip_one_byte(path, 10)),
    'a digest in MD5SUMS': ('MD5SUMS', change_a_digest),
    'the lines of MD5SUMS reversed': ('MD5SUMS', reverse_the_lines),
    'the lines of SHA256SUMS reversed': ('SHA256SUMS', reverse_the_lines),
}


@pytest.mark.parametrize('edit', HAND_EDITS)
def test_a_deposit_file_changed_by_hand_refuses_the_next_build_unless_forced(tree: Tree, edit: str) -> None:
    built(tree.request())
    whole = entries(tree.deposit)
    name, change = HAND_EDITS[edit]
    change(tree.deposit / name)
    assert entries(tree.deposit) != whole
    refused(tree.request(), entries(tree.deposit))

    # Forced, the build replaces it with what the run gives
    built(tree.request(force=True))
    assert entries(tree.deposit) == whole


@pytest.mark.parametrize(
    'where',
    ['outside the repository', 'a folder of the repository', 'tmp itself', "a link from tmp into the run's output"],
)
def test_a_destination_outside_zenodo_and_tmp_is_refused(tree: Tree, tmp_path: Path, where: str) -> None:
    destination = {
        'outside the repository': tmp_path / 'outside',
        'a folder of the repository': tree.root / 'elsewhere',
        'tmp itself': tree.root / 'tmp',
        "a link from tmp into the run's output": tree.root / 'tmp' / 'into-the-run',
    }[where]
    if where == "a link from tmp into the run's output":
        destination.parent.mkdir()
        destination.symlink_to(tree.root / 'Validation' / 'python-text', target_is_directory=True)
    else:
        destination.mkdir()
    before = entries(destination)
    for mode in ('final', 'draft'):
        refused(tree.request(mode=mode, destination=destination), before)


def test_a_text_member_that_holds_the_token_already_refuses_the_build(tree: Tree) -> None:
    built(tree.request())
    before = entries(tree.deposit)

    # The token in a run's own output that names no repository path, which a reader could not tell from the rule's work
    member = 'Validation/python-text/family__beta.txt'
    write_bytes(tree.root / member, f'{TOKEN.decode()}/notes\n'.encode())
    for mode in ('final', 'draft'):
        failures = refused(tree.request(mode=mode), before)

        # The refusal says what was read, and where: not a name, but the token
        assert failures == [f'a text member that holds {TOKEN.decode()} already, at {member}'], failures


def test_tables_that_differ_from_the_commit_refuse_a_final_build_and_a_draft_names_them(tree: Tree) -> None:
    # A comparison table changed in the working tree since the commit, as a running sweep leaves it
    table = tree.root / 'Validation' / 'parity_comparison.tsv'
    table.write_bytes(table.read_bytes() + b'family/gamma.py\tIDENTICAL\n')
    refused(tree.request(), {})

    # A draft is built, reads as one, and names the table
    built(tree.request(mode='draft'))
    assert 'Validation/parity_comparison.tsv' in readme_of(tree.deposit)
    assert mzt.verify(tree.deposit) == 3


def test_a_repository_the_deposit_cannot_cite_refuses_a_final_build_and_a_draft_names_why(tree: Tree) -> None:
    # The run's own repository, which has no remote: a reader has nowhere to fetch the commit it would cite
    harness = mzt.remote_citation('harness repository', tree.root, [mzt.ROSTER])
    assert harness.problems
    refused(tree.request(harness=harness), {})

    # A draft is built, reads as one, and gives every reason
    built(tree.request(mode='draft', harness=harness))
    readme = readme_of(tree.deposit)
    for problem in harness.problems:
        assert problem in readme
    assert mzt.verify(tree.deposit) == 3


# ------------------------------------------------------------------- the end check ---


def change_after_the_read(
    monkeypatch: pytest.MonkeyPatch, member: Path, change: Callable[[], None], stat_lags: bool
) -> None:
    """Make a change once, just after the build reads one member; with `stat_lags`, that member's `stat` stays.

    A file written in place from another node can show its new bytes on a
    network filesystem before its `stat` changes. One process cannot make that
    happen, so the member's `stat` is held at what the read saw.
    """
    read_member, fingerprint_of = mzt.read_member, mzt.fingerprint_of
    seen: dict[Path, tuple[int, ...]] = {}

    def read_then_change(path: Path) -> tuple[bytes, tuple[int, ...]]:
        data, fingerprint = read_member(path)
        if path == member and path not in seen:
            seen[path] = fingerprint
            change()
        return data, fingerprint

    def lagging_fingerprint(path: Path) -> tuple[int, ...]:
        return seen[path] if stat_lags and path in seen else fingerprint_of(path)

    monkeypatch.setattr(mzt, 'read_member', read_then_change)
    monkeypatch.setattr(mzt, 'fingerprint_of', lagging_fingerprint)


def flip_in_place(path: Path) -> None:
    """Change one bit of a file's middle byte, writing into the same file."""
    with path.open('r+b') as handle:
        handle.seek(path.stat().st_size // 2)
        byte = handle.read(1)
        handle.seek(-1, os.SEEK_CUR)
        handle.write(bytes([byte[0] ^ 0x01]))


def append_a_line(path: Path) -> None:
    """Add a line to the end of a file."""
    with path.open('ab') as handle:
        handle.write(b'a line written while the build ran\n')


# What changes after the build reads Validation/matlab-text/family__alpha.txt, and whether that member's stat lags
CHANGES = {
    "the member's bytes, in place, its stat lagging": ('Validation/matlab-text/family__alpha.txt', flip_in_place, True),
    "the member's bytes and size": ('Validation/matlab-text/family__alpha.txt', append_a_line, False),
    'a table': ('Validation/parity_comparison.tsv', append_a_line, False),
}


@pytest.mark.parametrize('mode', ['final', 'draft'])
@pytest.mark.parametrize('what', CHANGES)
def test_a_change_after_the_build_read_it_refuses_the_build(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, what: str, mode: str
) -> None:
    built(tree.request())
    before = entries(tree.deposit)
    changed, change, stat_lags = CHANGES[what]
    read = tree.root / 'Validation' / 'matlab-text' / 'family__alpha.txt'
    change_after_the_read(monkeypatch, read, lambda: change(tree.root / changed), stat_lags)

    # Refused, the deposit as it was, and the refusal names what changed
    failures = refused(tree.request(mode=mode), before)
    assert [failure for failure in failures if changed in failure], failures


# ----------------------------------------------------------------- Zenodo's limits ---


def stand_in_contents(tree: Tree, contents: tuple[mzt.Content, ...], number: int) -> tuple[mzt.Content, ...]:
    """A content table with a number of entries more, each a folder of one text file, into an archive of its own."""
    extra = []
    for index in range(number):
        source = f'Validation/stand-in-{index:03d}'
        write_bytes(tree.root / source / 'line.txt', b'a stand-in line\n')
        extra.append(mzt.Content(source, '*.txt', f'stand_in_{index:03d}.zip', 'text', 'a stand-in folder'))
    return (*contents, *extra)


def measured(tree: Tree) -> tuple[int, int]:
    """The number of files and of bytes of a final build of the run, built under tmp/."""
    destination = tree.root / 'tmp' / 'measured'
    destination.mkdir(parents=True)
    built(tree.request(destination=destination))
    files = entries(destination)
    shutil.rmtree(destination)
    return len(files), sum(len(data) for _, data in files.values())


def test_more_files_than_zenodo_takes_refuses_the_build(tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    files, _ = measured(tree)
    contents = mzt.CONTENTS

    # Entries enough for the limit exactly: built
    monkeypatch.setattr(mzt, 'CONTENTS', stand_in_contents(tree, contents, ZENODO_FILE_LIMIT - files))
    built(tree.request())
    assert len(entries(tree.deposit)) == ZENODO_FILE_LIMIT

    # One more: refused, and the deposit stays
    before = entries(tree.deposit)
    monkeypatch.setattr(mzt, 'CONTENTS', stand_in_contents(tree, contents, ZENODO_FILE_LIMIT - files + 1))
    refused(tree.request(), before)


def test_more_bytes_than_zenodo_takes_refuses_the_build(tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    # The builder carries Zenodo's limit on a record's bytes as one constant, which the test lowers
    limits = [
        name
        for name, value in vars(mzt).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == ZENODO_BYTE_LIMIT
    ]
    assert len(limits) == 1, f'the builder holds {len(limits)} constants equal to {ZENODO_BYTE_LIMIT:,}, not one'
    _, size = measured(tree)

    # A limit of the deposit's size exactly: built
    monkeypatch.setattr(mzt, limits[0], size)
    built(tree.request())

    # One byte less: refused, and the deposit stays
    before = entries(tree.deposit)
    monkeypatch.setattr(mzt, limits[0], size - 1)
    refused(tree.request(), before)


# ------------------------------------------------------------------------ verify ---


def test_verify_finds_a_flipped_byte_in_any_file_of_the_deposit(tree: Tree, tmp_path: Path) -> None:
    built(tree.request())
    for name in sorted(os.listdir(tree.deposit)):
        copy = tmp_path / 'copies' / name
        shutil.copytree(tree.deposit, copy)
        flip_one_byte(copy / name, (copy / name).stat().st_size // 2)
        assert mzt.verify(copy) == 1, name


def test_verify_finds_a_flipped_byte_inside_a_member_whose_archive_checksums_were_made_to_match(tree: Tree) -> None:
    built(tree.request())

    # The first stored member with bytes, and where its bytes begin after its local header
    archive, info = first_stored_member(tree.deposit)
    with archive.open('rb') as handle:
        handle.seek(info.header_offset)
        local_header = struct.unpack('<4s5H3I2H', handle.read(30))
    start = info.header_offset + 30 + local_header[9] + local_header[10]
    flip_one_byte(archive, start + info.file_size // 2)

    # The archive's lines in both checksum files rewritten to its new digests, so only the member can tell
    for sums, algorithm in (('MD5SUMS', hashlib.md5), ('SHA256SUMS', hashlib.sha256)):
        digest = algorithm(archive.read_bytes()).hexdigest()
        lines = (tree.deposit / sums).read_text(encoding='utf-8').splitlines()
        lines = [f'{digest}  {archive.name}' if line.endswith(f'  {archive.name}') else line for line in lines]
        (tree.deposit / sums).write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')
    assert mzt.verify(tree.deposit) == 1
    assert mzt.main(['--verify', str(tree.deposit)]) == 1


def listed_again(deposit: Path, name: str) -> None:
    """Make both checksum files agree with one file as it now is: its lines rewritten, or dropped if it is gone."""
    for sums, algorithm in (('MD5SUMS', hashlib.md5), ('SHA256SUMS', hashlib.sha256)):
        lines = (deposit / sums).read_text(encoding='utf-8').splitlines()
        lines = [line for line in lines if not line.endswith(f'  {name}')]
        if (deposit / name).exists():
            lines.append(f'{algorithm((deposit / name).read_bytes()).hexdigest()}  {name}')
        (deposit / sums).write_text(''.join(f'{line}\n' for line in lines), encoding='utf-8')


@pytest.mark.parametrize('name', ['README.md', 'LICENSE', 'MANIFEST.tsv'])
def test_verify_refuses_a_deposit_without_a_file_every_deposit_holds(tree: Tree, name: str) -> None:
    built(tree.request())

    # The file gone, and gone from both checksum files, so that they hold
    (tree.deposit / name).unlink()
    listed_again(tree.deposit, name)
    assert mzt.verify(tree.deposit) == 1


def test_verify_refuses_a_licence_that_is_not_the_legal_code(tree: Tree) -> None:
    built(tree.request())

    # Another licence's text, with both checksum files made to hold for it
    (tree.deposit / 'LICENSE').write_bytes(b'Another licence.\n')
    listed_again(tree.deposit, 'LICENSE')
    assert mzt.verify(tree.deposit) == 1


# ------------------------------------------------------------ a clone of the harness ---


def make_clone(base: Path) -> Tree:
    """A clone of the harness that ran the corpus itself, under base, with the package a repository of its own.

    The package's examples are committed in the package, which is linked at
    the clone's `src`, as the harness's README sets a clone up. The clone
    commits a README with the DOI line, and each repository has one remote, by
    an https URL, which is what a deposit cites.
    """
    tree = make_tree(base)
    package = base / 'package'
    for example in EXAMPLES:
        write_bytes(package / 'src' / 'spintropy' / 'examples' / example, python_source(example).encode('utf-8'))
    run_git(package, 'init', '-q')
    run_git(package, 'add', '--', 'src')
    run_git(package, 'commit', '-q', '-m', 'the package')
    run_git(package, 'remote', 'add', 'origin', 'https://example.org/package.git')

    # The harness without the package's files, which it reads through the link instead
    run_git(tree.root, 'rm', '-r', '-q', '--', 'src')
    (tree.root / 'src').symlink_to(package / 'src', target_is_directory=True)
    write_bytes(tree.root / 'README.md', f'# A stand-in harness\n\n{mzt.DOI_LINE} `{mzt.DOI_PLACEHOLDER}`.\n'.encode())
    run_git(tree.root, 'add', '--', 'README.md')
    run_git(tree.root, 'commit', '-q', '-m', 'the harness, its package in a repository of its own')
    run_git(tree.root, 'remote', 'add', 'origin', 'https://example.org/harness.git')
    return Tree(tree.root, run_git(tree.root, 'rev-parse', 'HEAD').strip())


@pytest.fixture
def clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    """A clone of the harness that ran the corpus, in the builder's environment, as the root the command line reads."""
    builder_environment(monkeypatch)
    made = make_clone(tmp_path)
    monkeypatch.setattr(mzt, 'ROOT', made.root)
    return made


def test_a_clone_that_ran_the_corpus_builds_a_final_deposit_of_its_run_citing_both_heads(
    clone: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mzt.main([]) == 0, capsys.readouterr().out
    assert mzt.verify(clone.deposit) == 0
    assert {archive: set(held) for archive, held in archived(clone.deposit).items()} == expected_members(clone.root)

    # The README cites each repository's HEAD at the URL a reader clones it from
    package_head = run_git(clone.root.parent / 'package', 'rev-parse', 'HEAD').strip()
    readme = readme_of(clone.deposit)
    assert f'https://example.org/harness.git, commit {clone.commit}' in readme
    assert f'https://example.org/package.git, commit {package_head}' in readme


def test_a_records_own_archives_unzipped_in_a_clone_are_never_built_into_another_record(
    clone: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mzt.main([]) == 0, capsys.readouterr().out
    record = entries(clone.deposit)

    # Without a run's files there is nothing to deposit
    for content in mzt.CONTENTS:
        if content.deposited:
            shutil.rmtree(clone.root / content.source, ignore_errors=True)
    assert mzt.main([]) == 2
    assert 'nothing to deposit' in capsys.readouterr().out

    # The record's archives unzipped at the clone's root, as its README says, put each file back at its path
    for name in sorted(record):
        if name.endswith('.zip'):
            with zipfile.ZipFile(clone.deposit / name) as archive:
                archive.extractall(clone.root)
    assert expected_members(clone.root) == {archive: set(held) for archive, held in archived(clone.deposit).items()}

    # Their text holds the token, so a final build and a draft each refuse every text member, and the record stays
    text_members = sorted(
        member for held in archived(clone.deposit).values() for member in held if content_of(member).kind == 'text'
    )
    for arguments in ([], ['--draft']):
        assert mzt.main(arguments) == 1
        output = capsys.readouterr().out
        for member in text_members:
            assert f'a text member that holds {TOKEN.decode()} already, at {member}' in output, (member, output)
        assert entries(clone.deposit) == record


def test_a_clone_edited_under_what_the_build_reads_refuses_a_final_build_and_a_draft_names_it(
    clone: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    # The roster changed in the clone's working tree since its HEAD, whose roster the build pairs the run with
    with (clone.root / mzt.ROSTER).open('a', encoding='utf-8') as handle:
        handle.write('family/gamma.py\tfamily/gamma.py\n')
    assert mzt.main([]) == 1
    assert 'commits and URLs that cannot be cited' in capsys.readouterr().out
    assert entries(clone.deposit) == {}

    # A draft is built, reads as one, and names why the harness cannot be cited
    assert mzt.main(['--draft']) == 0, capsys.readouterr().out
    assert mzt.verify(clone.deposit) == 3
    readme = readme_of(clone.deposit)
    assert 'harness repository: it differs from its HEAD under what the build reads' in readme
    assert mzt.ROSTER in readme


def test_the_repository_the_harness_is_exported_from_offers_verify_alone(
    tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # This run commits the package's examples itself, as the repository the harness is exported from does
    monkeypatch.setattr(mzt, 'ROOT', tree.root)
    assert mzt.main([]) == 1
    assert 'only --verify runs' in capsys.readouterr().out
    assert entries(tree.deposit) == {}

    # --verify runs there
    built(tree.request())
    assert mzt.main(['--verify']) == 0
