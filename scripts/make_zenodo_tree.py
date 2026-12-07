"""Build the Zenodo deposit of the published run: its captures, figures and terminal output, in ten files.

    .venv/bin/python scripts/make_zenodo_tree.py --verify           # check Zenodo/ before its files are uploaded
    .venv/bin/python scripts/make_zenodo_tree.py --verify DIR       # check a deposit downloaded into DIR
    .venv/bin/python scripts/make_zenodo_tree.py                    # in a clone that ran the corpus: its own run
    .venv/bin/python scripts/make_zenodo_tree.py --draft            # the same, marked not for upload
    .venv/bin/python scripts/make_zenodo_tree.py --plan             # the checks alone, into tmp/zenodo-plan/

Each reads or writes the whole deposit, about 21 GB, so on a host with SLURM it
runs in a job, and refuses outside one:

    bash scripts/submit/slurm/submit.sh -c 4 -t 1:00:00 scripts/submit/slurm/job.sbatch -- \\
        .venv/bin/python scripts/make_zenodo_tree.py --verify

WHAT THE DEPOSIT HOLDS
    Ten files, side by side, which is how a Zenodo record holds files:

      README.md             what the record is, how to use it, and the one rule its text was written under
      LICENSE               Creative Commons Attribution 4.0, the legal code as Creative Commons publishes it
      MANIFEST.tsv          every member of every archive: its size, its sha256, how it is stored
      MD5SUMS, SHA256SUMS   the other eight files' checksums, for `md5sum -c` and `sha256sum -c`
      five archives         cpu_python_captures.zip, cpu_matlab_captures.zip, cpu_figures.zip,
                            cpu_text.zip and gpu_arm.zip

    CONTENTS says which folder of a run's output goes into which archive. A
    member keeps the path it has in the harness, `Validation/python-data/...`,
    so `unzip -n` at the root of a clone of the harness puts every file where
    the harness's tools read it. The README, the archives' comments, the
    manifest and the archive writer are all made from CONTENTS, so none of them
    can disagree with what an archive holds. An entry that is off is never
    read, and the README names it with its reason. The logs of the runs have no
    entry, and no entry can reach them.

    Every member's time is 1980-01-01 00:00:00 and its mode 0644, and the
    members of an archive are in the order of their paths, so a build is a
    function of the members' bytes: a stored archive comes out byte for byte
    under any zlib, a deflated one under the same zlib.

THE ONE RULE
    In a text member, and only there, every occurrence of the absolute path of
    the repository the run used, where that path ends (the next character is not
    a letter, a digit, `_`, `.` or `-`), is written TOKEN, `<REPOSITORY>`. No
    other byte of any file differs from what the run left. The README states the
    rule. The path is found at run time, never written here.

WHAT REFUSES A BUILD
    Nothing overrides these, a draft's included:

      * the privacy scan. It reads every member's name, each text member after
        the rewrite, the text a PNG, a .npz or a .mat carries, and the files and
        archive comments the build writes, for each spelling of the
        repository's path, `/home/` and a lowercase letter, the builder's login
        after a `/` or a `~` (not when the login is root), and the pattern the
        caller passes; and the raw bytes of each .mat and .png for the same
        paths, `/home/` and the login, in UTF-8, UTF-16LE and UTF-32LE. A text
        member that holds TOKEN already or is not UTF-8, a .npz member that
        cannot be read without unpickling, a .mat that holds an HDF5 group, a
        link name beginning `#`, an attribute, a class or a type outside what
        the capture hook writes, and a member no reader here knows or that will
        not read, refuse it too, each named by what was read;
      * Zenodo's limits: more than ZENODO_FILES files, or more than
        ZENODO_BYTES bytes over every file the record would list;
      * the end check: once the archives are written, the source folders are
        listed again, every member is read again and must have the bytes it was
        archived with, and the tables must have the bytes they had when the
        build began;
      * the safety refusals, below.

    A final build also refuses on what a draft only reports, at the top of its
    README: a stale capture (its recorded source hash is not the source's at the
    export commit), a capture that records no hash or will not read, one that
    names no roster example, a capture the committed comparison table does not
    account for, a capture newer than the date that table was built, tables in
    the working tree that differ from the export commit, a figure or a terminal
    output that names no example, a composite without both its figures, an
    unexpected file in a source folder, and a commit, a URL or a DOI that cannot
    be cited.

WHERE IT RUNS
    The tool that exports the harness repository builds the deposit after it,
    and passes this module the commits to cite and the names its text may not
    use. In the repository the harness is exported from, this command offers
    `--verify` only. In a clone of the harness that ran the corpus itself, with
    the package linked at `src`, it builds a deposit of that run: from the
    clone's HEAD, with the Python examples at the package's HEAD, citing both
    repositories' HEADs and their remotes. A clone without a run's files stops
    with exit 2. A record is never rebuilt from its own archives: unzipped in a
    clone they put each file where the harness's tools read it, but their text
    holds TOKEN already, which refuses a build. `--verify` checks a download.

SAFETY
    It writes only into `<root>/Zenodo`, or a folder under `<root>/tmp`, and
    never makes `Zenodo/`, which may be a link to storage that can hold it. It
    builds in `Zenodo/.zenodo-build/`, then swaps the files in, `SHA256SUMS`
    last, so a folder with a `SHA256SUMS` is a whole deposit. A `Zenodo/` whose
    files are not the ones its SHA256SUMS lists, with the sha256s it lists, or
    whose MD5SUMS and SHA256SUMS are not, byte for byte, what a build writes
    for those files, is refused unless `--force` is given; one that holds
    anything but the deposit's own files is refused whatever is given. It never
    removes a directory but its own staging folder, and never follows a link
    inside the destination. It reads the run's files and never writes them.

EXIT CODES
    0 built, or a whole final deposit verified; 1 refused, or a mismatch; 2 a
    bad command line, nothing to deposit, or no deposit to verify; 3 a whole
    draft verified.
"""

from __future__ import annotations

import argparse
import fnmatch
import getpass
import hashlib
import io
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import zipfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_corpus  # noqa: E402
from compare_figures import FIGURE_NAME, capture_key_of  # noqa: E402
from corpus import Row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The destination's name at the root, and the folder a build stages in inside it
DEPOSIT = 'Zenodo'
STAGING = '.zenodo-build'
# Where a plan writes, under the root's tmp/
PLAN = 'zenodo-plan'

# What the repository's path becomes in a text member, and the characters that would continue the path's last name
TOKEN = b'<REPOSITORY>'
NAME_CHARACTER = rb'[A-Za-z0-9_.-]'

# The record's licence: Creative Commons' plain-text legal code, as published, and its sha256
LEGAL_CODE = 'scripts/zenodo/cc-by-4.0-legalcode.txt'
LEGAL_CODE_SHA256 = '9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411'

# The files a build writes beside the archives; the two checksum files list the other eight
WRITTEN = ('README.md', 'LICENSE', 'MANIFEST.tsv')
SUMS = ('MD5SUMS', 'SHA256SUMS')

# MANIFEST.tsv's columns, one row per member
MANIFEST_COLUMNS = ('archive', 'member', 'bytes', 'sha256', 'method', 'rewritten')

# Zenodo's limits on one record, as its documentation gives them: the files it lists, and their bytes in all
ZENODO_FILES = 100
ZENODO_BYTES = 50_000_000_000

# Every member's time, the earliest a ZIP holds; its mode, a regular file of 0644; made on Unix
EPOCH = (1980, 1, 1, 0, 0, 0)
MEMBER_MODE = 0o100644
UNIX = 3
# DEFLATE's level for text, and the slices a member is written in
LEVEL = 6
SLICE = 4 << 20
# The ZipInfo attribute that holds a member's level: Python 3.13 names it compress_level, earlier ones _compresslevel
LEVEL_ATTRIBUTE = 'compress_level' if 'compress_level' in zipfile.ZipInfo.__slots__ else '_compresslevel'

# The two arms' output roots, the corpus, and the two source trees a capture records a hash of
ARMS = {'Validation': 'the CPU arm', 'ValidationGPU': 'the GPU arm'}
ROSTER = 'Validation/corpus/roster.txt'
# The examples whose source was rewritten after its capture without a change to what it computes:
# example, the sha256 its captures record, its sha256 at the export commit, and what differs
REFORMATTED = 'Validation/corpus/reformatted_sources.tsv'
MATLAB_COPIES = 'Validation/matlab-examples'
PYTHON_EXAMPLES = 'src/spintropy/examples'

# The tables the deposit pairs with. A final build refuses while any differs from the export commit, and every
# build refuses if one changes while it runs.
TABLES = (
    'Validation/spintropy_runtimes.tsv',
    'Validation/matlab_runtimes.tsv',
    'Validation/parity_comparison.tsv',
    'Validation/parity_comparison.built',
    'ValidationGPU/spintropy_runtimes.tsv',
    'ValidationGPU/matlab_runtimes.tsv',
    'ValidationGPU/parity_comparison.tsv',
    'ValidationGPU/parity_comparison.built',
)

# The harness README's line that carries the record's DOI, its placeholder, and a DOI Zenodo or its sandbox gives
DOI_LINE = '> Zenodo record, linked here when it is deposited:'
DOI_PLACEHOLDER = 'ZENODO_VERSION_DOI'
DOI = re.compile(r'(?<![0-9])10\.(?:5281|5072)/zenodo\.[0-9]+(?![0-9])')

# The attributes a capture's .mat may carry, and the signature every PNG opens with
MAT_ATTRIBUTES = frozenset({'MATLAB_class', 'MATLAB_int_decode', 'MATLAB_empty'})
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'

# What the scan reads a finding as: a name the deposit may not carry, or a form of a member it does not read
NAME_FOUND = 'a name the deposit may not carry'
TOKEN_FOUND = f'a text member that holds {TOKEN.decode()} already'
NOT_UTF8 = 'a text member that is not UTF-8'
NPZ_FORM = 'a .npz member the build does not read'
MAT_FORM = 'a .mat form the capture hook does not write'
UNREADABLE = 'a member that would not read'
UNKNOWN_KIND = 'a member of a kind no reader here knows'

# Exit codes
EXIT_OK, EXIT_REFUSED, EXIT_NOTHING, EXIT_DRAFT = 0, 1, 2, 3

# The README's first line in a draft and in a plan, and the heading the citation lines sit under
DRAFT_BANNER = '# DRAFT, NOT FOR UPLOAD'
PLAN_BANNER = '# PLAN: NOTHING WAS DEPOSITED'
CITED = '## Where it came from'


@dataclass(frozen=True)
class Content:
    """One folder of a run's output, and where it goes in the deposit."""

    # The folder, relative to the repository root
    source: str
    # Which of its files: a file-name glob, with `**/` before it to reach into subfolders
    pattern: str
    # The archive it goes into
    archive: str
    # 'binary', stored as it is, or 'text', deflated, with the repository's path written as TOKEN
    kind: str
    # What it holds, in a phrase: the README and the archive's comment are written from it
    what: str
    # Whether it is deposited; an entry that is off is named in the README with its reason, and never read
    deposited: bool = True
    reason: str = ''

    @property
    def arm(self) -> str:
        """The output root the folder is under."""
        return self.source.split('/', 1)[0]

    @property
    def folder(self) -> str:
        """The folder's path under its output root."""
        return self.source.split('/', 1)[1]

    @property
    def recursive(self) -> bool:
        """Whether its pattern reaches into subfolders."""
        return self.pattern.startswith('**/')

    @property
    def names(self) -> str:
        """The glob its files' names match."""
        return self.pattern.rsplit('/', 1)[-1]


CONTENTS = (
    Content(
        'Validation/python-data', '*.npz', 'cpu_python_captures.zip', 'binary', 'the arrays each Python run returned'
    ),
    Content(
        'Validation/matlab-data', '*.mat', 'cpu_matlab_captures.zip', 'binary', 'the arrays each MATLAB run returned'
    ),
    Content('Validation/python-plots', '**/*.png', 'cpu_figures.zip', 'binary', 'the figures each Python run drew'),
    Content('Validation/matlab-plots', '*.png', 'cpu_figures.zip', 'binary', 'the figures each MATLAB run drew'),
    Content('Validation/figureComparison', '*.png', 'cpu_figures.zip', 'binary', 'each pair of figures side by side'),
    Content('Validation/python-text', '*.txt', 'cpu_text.zip', 'text', "each Python run's terminal output"),
    Content('Validation/matlab-text', '*.txt', 'cpu_text.zip', 'text', "each MATLAB run's terminal output"),
    Content('ValidationGPU/python-data', '*.npz', 'gpu_arm.zip', 'binary', 'the arrays each Python run returned'),
    Content('ValidationGPU/matlab-data', '*.mat', 'gpu_arm.zip', 'binary', 'the arrays each MATLAB run returned'),
    Content('ValidationGPU/python-plots', '**/*.png', 'gpu_arm.zip', 'binary', 'the figures each Python run drew'),
    Content('ValidationGPU/matlab-plots', '*.png', 'gpu_arm.zip', 'binary', 'the figures each MATLAB run drew'),
    Content('ValidationGPU/figureComparison', '*.png', 'gpu_arm.zip', 'binary', 'each pair of figures side by side'),
    Content('ValidationGPU/python-text', '*.txt', 'gpu_arm.zip', 'text', "each Python run's terminal output"),
    Content('ValidationGPU/matlab-text', '*.txt', 'gpu_arm.zip', 'text', "each MATLAB run's terminal output"),
    # Off until it is decided where the paper's figures go. Turning it on is this entry, with its folder; a suffix
    # other than .png, .npz and .mat, a PDF among them, has no reader in scan_binary and refuses the build until one
    # is written
    Content(
        'Validation/paper/figures',
        '*',
        'paper_figures.zip',
        'binary',
        "the paper's figures",
        deposited=False,
        reason="where the paper's figures are published is decided when the paper is written",
    ),
)


@dataclass(frozen=True)
class Citation:
    """A repository the deposit cites: the commit and the URL a reader clones it from, or why it cannot be cited."""

    # What the README calls it
    label: str
    commit: str | None
    url: str | None
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class Request:
    """One build: what it reads, where it writes, and what it may cite."""

    # The repository the run's files are under, and its commit whose tables, roster and MATLAB copies it pairs with
    root: Path
    source: str
    # Zenodo/ for a draft or a final build; a folder under tmp/ for a plan
    destination: Path
    # 'plan', 'draft' or 'final'
    mode: str
    # Names the deposit's text may not carry beyond the generic ones; None for the generic ones alone
    private_reference: re.Pattern[str] | None
    harness: Citation
    package: Citation
    # The text that holds DOI_LINE: the harness's README at the export commit
    readme: str
    # Whether a destination whose files are not what its last build left may be replaced
    force: bool = False
    # Where the Python examples are read from, at which commit, and their folder there; None for root and source
    python_repository: Path | None = None
    python_commit: str | None = None
    python_examples: str = PYTHON_EXAMPLES
    # Whether an arm whose table's date is not at the export commit is a note rather than a reason, as in a clone
    undated_arm_is_a_note: bool = False
    # The scratch folder a plan, or a deposit that is not Zenodo/, is written under; None for the root's tmp/
    scratch: Path | None = None


@dataclass
class Member:
    """One file of a source folder, as the deposit holds it."""

    content: Content
    # Its path in the archive, which is its path relative to the root, and where it is read from
    name: str
    path: Path
    size: int
    # What the build pass found: the deposited bytes' sha256, the read bytes' sha256, and the file's fingerprint
    sha256: str = '-'
    original_sha256: str = ''
    rewritten: bool = False
    fingerprint: tuple[int, ...] = ()


@dataclass(frozen=True)
class Capture:
    """What one capture records about its own source, or why it would not read."""

    arm: str
    side: str
    stem: str
    block: str | None
    failure: str | None


@dataclass(frozen=True)
class Reason:
    """One kind of problem a final deposit may not have, with every case of it."""

    title: str
    cases: tuple[str, ...]


@dataclass(frozen=True)
class Record:
    """What the export commit says about the run: the roster, the sources' hashes, and each arm's committed table."""

    # Capture key -> roster row
    rows: dict[str, Row]
    # Roster path -> sha256 of the Python source, and of the MATLAB copy, at the commit; None when it is absent
    python_sha256: dict[str, str | None]
    matlab_sha256: dict[str, str | None]
    # Arm -> example -> verdict, and arm -> the date the table was built; None when the commit lacks the file
    verdicts: dict[str, dict[str, str] | None]
    built: dict[str, date | None]
    # Roster path -> (the sha256 a capture may record, the sha256 at the commit), from REFORMATTED; empty without it
    reformatted: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass
class Findings:
    """What the scan found: where, what was read there, and what kind of finding it is."""

    cases: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, where: str, matched: str, kind: str = NAME_FOUND) -> None:
        """Record one finding; a name the deposit may not carry unless another kind is given."""
        self.cases.append((where, matched, kind))


def git(repository: Path, *args: str) -> str:
    """Run git in a repository and return its output; a failure stops with git's message."""

    result = subprocess.run(['git', *args], cwd=repository, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f'git {" ".join(args)} failed in {repository}:\n{result.stderr.strip()}')
    return result.stdout


def blobs(repository: Path, commit: str, paths: Iterable[str]) -> dict[str, bytes | None]:
    """Each path's bytes at a commit, None for a path that is not a file there, from one `git cat-file --batch`."""

    wanted = list(dict.fromkeys(paths))
    if not wanted:
        return {}
    query = ''.join(f'{commit}:{path}\n' for path in wanted).encode('utf-8')
    result = subprocess.run(['git', 'cat-file', '--batch'], cwd=repository, input=query, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f'git cat-file --batch failed in {repository}:\n{result.stderr.decode(errors="replace")}')
    stream = io.BytesIO(result.stdout)
    found: dict[str, bytes | None] = {}
    for path in wanted:
        header = stream.readline().split()
        # `<object> <type> <size>` and the object, or `<name> missing`
        if len(header) == 3 and header[2].isdigit():
            body = stream.read(int(header[2]))
            stream.read(1)
            found[path] = body if header[1] == b'blob' else None
        else:
            found[path] = None
    return found


def sha256_of_bytes(data: bytes | None) -> str | None:
    """The sha256 of some bytes, or None for none."""

    return None if data is None else hashlib.sha256(data).hexdigest()


def spellings(root: Path) -> list[str]:
    """The repository's absolute path as a run may have written it, longest first.

    The path as given and as resolved, and, for this module's own repository,
    the path its file was loaded by.
    """

    found = {str(root), str(root.resolve())}
    if root.resolve() == ROOT:
        found.add(str(Path(os.path.abspath(__file__)).parents[1]))
    return sorted(found, key=len, reverse=True)


def job_refusal() -> str | None:
    """Why this process may not read the deposit's gigabytes here, or None.

    It reads whether `sbatch` is on PATH, and SLURM_JOB_ID and
    SPINTROPY_JOB_SCRIPT: where there is a scheduler, both must be set, which
    the harness's job scripts do. A host with no `sbatch` is a workstation, and
    runs it.
    """

    if shutil.which('sbatch') is None:
        return None
    if os.environ.get('SLURM_JOB_ID') and os.environ.get('SPINTROPY_JOB_SCRIPT'):
        return None
    return (
        'the deposit reads and writes about 21 GB, and this host has a scheduler: run it in a job, as\n'
        '    bash scripts/submit/slurm/submit.sh -c 4 -t 1:00:00 scripts/submit/slurm/job.sbatch -- <the same command>'
    )


def nothing_to_deposit(root: Path) -> str | None:
    """The message for the first deposited folder that is not there, or None when every one is."""

    for content in CONTENTS:
        if content.deposited and not (root / content.source).is_dir():
            return (
                f"nothing to deposit: {content.source}/ does not exist. A deposit is built from a run's own files. "
                "The published run's are in its Zenodo record: its archives unzip here for the harness's tools, "
                'and --verify checks a download of it.'
            )
    return None


def archive_names() -> list[str]:
    """The archives the deposited entries of CONTENTS fill, in order."""

    return sorted({content.archive for content in CONTENTS if content.deposited})


def deposit_names() -> list[str]:
    """Every file a build leaves in the destination."""

    return [*WRITTEN, *SUMS, *archive_names()]


def is_inside(path: Path, folder: Path) -> bool:
    """Whether a resolved path is a folder or lies inside it."""

    return path == folder or folder in path.parents


def staging_is_ours(staging: Path) -> bool:
    """Whether a staging folder holds nothing but regular files a build writes."""

    names = set(deposit_names())
    for entry in os.scandir(staging):
        if entry.name not in names or not stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode):
            return False
    return True


def read_sums(path: Path) -> dict[str, str]:
    """A checksum file's lines as name -> digest; ValueError on a line not in `<hex>  <name>` form."""

    found = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        digest, separator, name = line.partition('  ')
        if not separator or not re.fullmatch(r'[0-9a-f]{32}|[0-9a-f]{64}', digest) or not name:
            raise ValueError(f'{path.name}: not a checksum line: {line!r}')
        found[name] = digest
    return found


def digests_of(path: Path) -> tuple[str, str]:
    """A file's sha256 and md5, from one read."""

    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(SLICE), b''):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def destination_refusals(root: Path, destination: Path, mode: str, force: bool, scratch: Path | None) -> list[str]:
    """Why a build may not write into its destination, or nothing. It changes nothing.

    A plan writes under the scratch folder, the root's tmp/ unless another is
    given. A draft or a final build writes into `<root>/Zenodo`, which must
    exist, or a folder under the scratch folder; never the root,
    one of its ancestors, or anything under the run's output roots. The
    destination may hold only the deposit's own files and a staging folder. A
    staging folder is a build that did not finish, and is refused until a
    person has read it, or `force` removes it. The deposit's files must be
    exactly those its SHA256SUMS lists, each with its listed sha256, and its
    SHA256SUMS and MD5SUMS byte for byte what a build writes from those files'
    digests, unless `force` is given. Anything else in it refuses whatever is
    given.
    """

    resolved_root = root.resolve()
    temporary = (scratch or root / 'tmp').resolve()
    target = destination.resolve()
    if mode == 'plan':
        if not is_inside(target, temporary) or target == temporary:
            return [f'a plan writes under {temporary}/, not {destination}']
        return []
    if destination != root / DEPOSIT and not (is_inside(target, temporary) and target != temporary):
        return [f'a deposit is built into {root / DEPOSIT}, or a folder under {temporary}/, not {destination}']
    if is_inside(resolved_root, target):
        return [f'{destination} resolves to {target}, which holds the repository']
    for arm in ARMS:
        if is_inside(target, (root / arm).resolve()):
            return [f'{destination} resolves to {target}, inside {arm}/, which a build reads and never writes']
    if not destination.is_dir():
        return [
            f'{destination} does not exist. A build never makes it: make it, or a link to storage that can hold '
            'about 21 GB, then build again'
        ]

    problems = []
    names = set(deposit_names())
    present = []
    for entry in sorted(os.scandir(destination), key=lambda entry: entry.name):
        mode_bits = entry.stat(follow_symlinks=False).st_mode
        if entry.name == STAGING and stat.S_ISDIR(mode_bits):
            if not force or not staging_is_ours(Path(entry.path)):
                problems.append(
                    f'{entry.path} is the staging folder of a build that did not finish: read it, remove it, and '
                    'build again' + ('' if force else ', or pass the force flag to remove it')
                )
        elif entry.name not in names or not stat.S_ISREG(mode_bits):
            problems.append(f'{entry.path} is not a file a build writes; it is never removed, forced or not')
        else:
            present.append(entry.name)
    if problems or not present or force:
        return problems

    # The files a deposit holds must be what its last build left, byte for byte
    sums = destination / 'SHA256SUMS'
    if not sums.is_file():
        return [f'{destination} holds files a build writes but no SHA256SUMS, so it is not a deposit']
    try:
        listed = read_sums(sums)
    except ValueError as error:
        return [f'{destination}: {error}']
    expected = set(listed) | set(SUMS)
    if set(present) != expected:
        unlisted = sorted(set(present) - expected)
        absent = sorted(expected - set(present))
        return [f'{destination} is not what its last build left: unlisted {unlisted}, absent {absent}']
    digests = {name: digests_of(destination / name) for name in sorted(listed)}
    changed = [name for name in sorted(listed) if digests[name][0] != listed[name]]

    # Each checksum file as a build writes it from those files' digests: one line a file, in the order of their names
    for name, index in (('SHA256SUMS', 0), ('MD5SUMS', 1)):
        written = ''.join(f'{digests[listed_name][index]}  {listed_name}\n' for listed_name in sorted(listed))
        if (destination / name).read_bytes() != written.encode('utf-8'):
            changed.append(name)
    if changed:
        return [f'{destination} holds changes no build made, in {changed}; pass the force flag to replace them']
    return []


def too_many_files() -> str | None:
    """Why the deposit's files are more than a Zenodo record lists, or None: it counts what CONTENTS names."""

    count = len(deposit_names())
    if count > ZENODO_FILES:
        return f'the deposit would be {count} files, more than the {ZENODO_FILES} a Zenodo record lists'
    return None


def preflight(root: Path, destination: Path, mode: str, force: bool, scratch: Path | None = None) -> list[str]:
    """Every refusal made before anything is written: the job, the number of files, the run's files, the destination."""

    problems = []
    refused = job_refusal()
    if refused:
        problems.append(refused)
    crowded = too_many_files()
    if crowded:
        problems.append(crowded)
    missing = nothing_to_deposit(root)
    if missing:
        problems.append(missing)
    problems += destination_refusals(root, destination, mode, force, scratch)
    return problems


def list_members(root: Path, content: Content) -> tuple[list[Member], list[str]]:
    """Every file of a deposited folder that its pattern takes, and every entry the folder holds that it does not.

    A hidden file, a link, a subfolder the pattern does not reach and a file
    the pattern does not match are each named, never taken. The folder itself
    may be a link to another device, which is read through.
    """

    members: list[Member] = []
    strays: list[str] = []

    def walk(directory: Path, relative: str) -> None:
        for entry in sorted(os.scandir(directory), key=lambda entry: entry.name):
            name = f'{content.source}/{relative}{entry.name}'
            if entry.name.startswith('.'):
                strays.append(f'{name}: a hidden file')
            elif entry.is_symlink():
                strays.append(f'{name}: a link')
            elif entry.is_dir(follow_symlinks=False):
                if content.recursive:
                    walk(Path(entry.path), f'{relative}{entry.name}/')
                else:
                    strays.append(f'{name}: a folder its pattern does not reach')
            elif not entry.is_file(follow_symlinks=False):
                strays.append(f'{name}: not a regular file')
            elif not fnmatch.fnmatchcase(entry.name, content.names):
                strays.append(f'{name}: a file its pattern does not take')
            else:
                size = entry.stat(follow_symlinks=False).st_size
                members.append(Member(content, name, Path(entry.path), size))

    walk(root / content.source, '')
    if not members:
        strays.append(f'{content.source}/: it holds no file its pattern takes')
    return members, strays


def list_all(root: Path) -> tuple[dict[str, list[Member]], list[str]]:
    """Every deposited member, by archive in path order, and every stray entry of a source folder."""

    by_archive: dict[str, list[Member]] = {name: [] for name in archive_names()}
    strays: list[str] = []
    for content in CONTENTS:
        if content.deposited:
            members, found = list_members(root, content)
            by_archive[content.archive] += members
            strays += found
    for members in by_archive.values():
        members.sort(key=lambda member: member.name)
    return by_archive, strays


def read_roster_text(text: str) -> list[Row]:
    """The roster's rows from its text, two tab-separated columns a line, as the corpus reader reads its file."""

    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        fields = line.split('\t')
        if len(fields) != 2:
            raise SystemExit(f'{ROSTER}:{number} has {len(fields)} column(s), expected 2')
        rows.append(Row(*fields))
    return rows


def read_verdicts(text: bytes) -> dict[str, str]:
    """A comparison table's verdict of each example."""

    lines = text.decode('utf-8').splitlines()
    header = lines[0].split('\t')
    example, verdict = header.index('example'), header.index('verdict')
    return {fields[example]: fields[verdict] for fields in (line.split('\t') for line in lines[1:] if line)}


def read_reformatted(text: str) -> dict[str, tuple[str, str]]:
    """REFORMATTED's rows: each example with the two hashes of its source, at the capture and at the commit."""

    pairs = {}
    for number, line in enumerate(text.splitlines()[1:], start=2):
        if not line.strip():
            continue
        fields = line.split('\t')
        if len(fields) != 4:
            raise SystemExit(f'{REFORMATTED}:{number} has {len(fields)} column(s), expected 4')
        pairs[fields[0]] = (fields[1].lower(), fields[2].lower())
    return pairs


def read_record(request: Request) -> Record:
    """The roster, the sources' hashes and each arm's committed table, all at the commits the request names."""

    roster = blobs(request.root, request.source, [ROSTER])[ROSTER]
    if roster is None:
        raise SystemExit(f'{ROSTER} is not in {request.source[:12]}')
    rows = read_roster_text(roster.decode('utf-8'))
    python_repository = request.python_repository or request.root
    python_commit = request.python_commit or request.source
    python_paths = {row.py: f'{request.python_examples}/{row.py}' for row in rows}
    python_blobs = blobs(python_repository, python_commit, python_paths.values())
    matlab_paths = {row.m_file: f'{MATLAB_COPIES}/{row.m_file}' for row in rows}
    matlab_blobs = blobs(request.root, request.source, matlab_paths.values())
    tables = blobs(
        request.root,
        request.source,
        [f'{arm}/parity_comparison.{suffix}' for arm in ARMS for suffix in ('tsv', 'built')],
    )
    reformatted = blobs(request.root, request.source, [REFORMATTED])[REFORMATTED]
    verdicts: dict[str, dict[str, str] | None] = {}
    built: dict[str, date | None] = {}
    for arm in ARMS:
        table, stamp = tables[f'{arm}/parity_comparison.tsv'], tables[f'{arm}/parity_comparison.built']
        verdicts[arm] = None if table is None else read_verdicts(table)
        built[arm] = None if stamp is None else date.fromisoformat(stamp.decode('utf-8').strip())
    return Record(
        rows={capture_key_of(row.py): row for row in rows},
        python_sha256={example: sha256_of_bytes(python_blobs[path]) for example, path in python_paths.items()},
        matlab_sha256={name: sha256_of_bytes(matlab_blobs[path]) for name, path in matlab_paths.items()},
        verdicts=verdicts,
        built=built,
        reformatted={} if reformatted is None else read_reformatted(reformatted.decode('utf-8')),
    )


def table_bytes(root: Path) -> dict[str, bytes | None]:
    """Each table's bytes in the working tree, None for one that is not there."""

    return {path: (root / path).read_bytes() if (root / path).is_file() else None for path in TABLES}


def tables_differ(request: Request, tables: dict[str, bytes | None]) -> list[str]:
    """The tables whose bytes, as read into `tables`, are not their bytes at the export commit."""

    committed = blobs(request.root, request.source, TABLES)
    differ = []
    for path in TABLES:
        on_disk = tables[path]
        if on_disk != committed[path]:
            if committed[path] is None:
                differ.append(f'{path}: not in {request.source[:12]}')
            elif on_disk is None:
                differ.append(f'{path}: not in the working tree')
            else:
                differ.append(f'{path}: differs from {request.source[:12]}')
    return differ


def side_of(content: Content) -> str | None:
    """'python' or 'matlab' for a folder of captures; None for any other folder."""

    return {'python-data': 'python', 'matlab-data': 'matlab'}.get(content.folder)


def capture_time(block: str | None) -> date | None:
    """The local date a capture's provenance block says it was captured on; None when it does not say."""

    stamp = compare_corpus.parse_provenance(block).get('captured_utc', '')
    try:
        return datetime.fromisoformat(stamp.replace('Z', '+00:00')).astimezone().date()
    except ValueError:
        return None


def consistency(
    request: Request,
    record: Record,
    by_archive: dict[str, list[Member]],
    captures: list[Capture],
    strays: list[str],
    tables: dict[str, bytes | None],
) -> tuple[list[Reason], list[str]]:
    """Every reason a final deposit may not be built from these members and captures, and the notes it carries.

    Reads the captures' provenance, the members' names, the record of the
    export commit, and the tables' bytes as the build first read them.
    """

    cases: dict[str, list[str]] = {}
    notes: list[str] = []
    reformatted = 0

    def add(title: str, case: str) -> None:
        cases.setdefault(title, []).append(case)

    # Each capture against the source its name implies, at the commit, and against its arm's table's date
    for capture in captures:
        where = f'{capture.arm}/{capture.side}-data/{capture.stem}'
        row = record.rows.get(capture.stem)
        if row is None:
            add('captures that name no roster example', where)
            continue
        if capture.failure is not None:
            add('captures that would not read', f'{where}: {capture.failure}')
            continue
        recorded = compare_corpus.parse_provenance(capture.block).get('source_sha256', '').lower()
        source = record.python_sha256[row.py] if capture.side == 'python' else record.matlab_sha256[row.m_file]
        if not recorded or recorded.startswith('unavailable'):
            add('captures that record no source hash', where)
        elif source is None:
            add('captures whose source is not at the export commit', where)
        elif capture.side == 'python' and record.reformatted.get(row.py) == (recorded, source):
            reformatted += 1
        elif recorded != source:
            add('stale captures: the source changed after the capture', f'{where}: recorded {recorded[:12]}')
        built = record.built[capture.arm]
        captured = capture_time(capture.block)
        if captured is None:
            add('captures that record no capture time', where)
        elif built is not None and captured > built:
            add('captures newer than their table', f'{where}: captured {captured}, the table built {built}')

    # A capture whose source REFORMATTED pairs with the commit's is the commit's code under an earlier text
    if reformatted:
        notes.append(
            f'a capture of the source as it reads at the cited commit, for {reformatted} Python capture(s): each was '
            f'taken before its example was rewritten without a change to what it computes, and {REFORMATTED} in the '
            'harness repository pairs the source it records with the source at the commit and says what differs'
        )

    # An arm whose table's date is not at the commit cannot be checked for captures newer than it
    for arm in ARMS:
        if record.built[arm] is None:
            undated = f'{arm}/parity_comparison.built is not at the export commit'
            if request.undated_arm_is_a_note:
                notes.append(f'{ARMS[arm]}: its captures were not checked against the date of its table ({undated})')
            else:
                add("tables whose date is not committed, so their arm's captures cannot be checked", undated)

    # Each arm's committed table against the captures present
    held: dict[tuple[str, str], set[str]] = {}
    for capture in captures:
        held.setdefault((capture.arm, capture.side), set()).add(capture.stem)
    for arm in ARMS:
        verdicts = record.verdicts[arm]
        python = held.get((arm, 'python'), set())
        matlab = held.get((arm, 'matlab'), set())
        if verdicts is None:
            add('comparison tables not at the export commit', f'{arm}/parity_comparison.tsv')
            continue
        rows = {capture_key_of(example): verdict for example, verdict in verdicts.items()}
        for stem, verdict in sorted(rows.items()):
            lacking = {'python': stem not in python, 'matlab': stem not in matlab}
            if verdict == 'MISSING(python+matlab)':
                wrong = stem in python or stem in matlab
            elif verdict == 'MISSING(python)':
                wrong = stem in python or lacking['matlab']
            elif verdict == 'MISSING(matlab)':
                wrong = stem in matlab or lacking['python']
            else:
                wrong = lacking['python'] or lacking['matlab']
            if wrong:
                add('captures the committed table does not account for', f'{arm}: {stem} reads {verdict}')
        for stem in sorted((python | matlab) - set(rows)):
            add('captures the committed table does not account for', f'{arm}: {stem} has no row')

    # Each figure and terminal output names an example; each composite has both its figures
    for arm in ARMS:
        names: dict[str, list[str]] = {}
        for members in by_archive.values():
            for member in members:
                if member.content.arm == arm:
                    names.setdefault(member.content.folder, []).append(member.name.rsplit('/', 1)[-1])
        for folder in ('python-plots', 'matlab-plots', 'figureComparison'):
            for name in names.get(folder, []):
                match = FIGURE_NAME.match(name)
                if match is None or match['example'] not in record.rows:
                    add('figures that name no roster example', f'{arm}/{folder}/{name}')
        for folder in ('python-text', 'matlab-text'):
            for name in names.get(folder, []):
                if not name.endswith('.txt') or name[: -len('.txt')] not in record.rows:
                    add('terminal outputs that name no roster example', f'{arm}/{folder}/{name}')
        repeated = sorted({name for name in names.get('python-plots', []) if names['python-plots'].count(name) > 1})
        for name in repeated:
            add('figure names that repeat across subfolders', f'{arm}/python-plots: {name}')
        figures = {side: set(names.get(f'{side}-plots', [])) for side in ('python', 'matlab')}
        for name in names.get('figureComparison', []):
            if name not in figures['python'] or name not in figures['matlab']:
                add('unpaired composites: a figure of the pair is missing', f'{arm}/figureComparison/{name}')

    # The folders, the tables and, except in a plan, the commits the deposit cites
    for stray in strays:
        add('unexpected files in a source folder, left out', stray)
    for differ in tables_differ(request, tables):
        add('tables not committed: the working tree differs from the export commit', differ)
    for citation in (request.harness, request.package) if request.mode != 'plan' else ():
        for problem in citation.problems:
            add('commits and URLs that cannot be cited', f'{citation.label}: {problem}')
    _, problem = read_doi(request.readme)
    if problem:
        add('a DOI that cannot be read', problem)
    reasons = [Reason(title, tuple(found)) for title, found in cases.items()]
    return reasons, notes


def read_doi(readme: str) -> tuple[str | None, str | None]:
    """The record's DOI from the harness README's DOI line, and why it cannot be read, if it cannot.

    The line holds the placeholder, and there is no DOI yet, or exactly one
    DOI of Zenodo or its sandbox, written any number of times.
    """

    lines = [line for line in readme.splitlines() if line.startswith(DOI_LINE)]
    if len(lines) != 1:
        return None, f'the harness README has {len(lines)} lines that begin {DOI_LINE!r}, not one'
    rest = lines[0][len(DOI_LINE) :]
    found = sorted(set(DOI.findall(rest)))
    if DOI_PLACEHOLDER in rest and not found:
        return None, None
    if len(found) == 1 and DOI_PLACEHOLDER not in rest:
        return found[0], None
    return None, f'the DOI line must hold {DOI_PLACEHOLDER} or exactly one Zenodo DOI: {rest.strip()!r}'


class Scanner:
    """Finds what the deposit may not carry, in text and in raw bytes.

    In text it reads, line by line: each spelling of the repository's
    absolute path; `/home/` followed by a lowercase letter; the builder's
    login, case for case, after a `/` or a `~` and ending at a word boundary
    (left out when the login is root, which every MATLAB capture's scratch
    path names); and the pattern the caller passes, as given. In raw bytes it
    reads the same paths, `/home/`, `/<login>` and `~<login>` as literal
    strings, each in UTF-8, UTF-16LE and UTF-32LE. All of these but the
    caller's pattern are found at run time.
    """

    def __init__(self, root: Path, private_reference: re.Pattern[str] | None) -> None:
        login = getpass.getuser()
        paths = spellings(root)
        generic = [re.escape(path) for path in paths] + [r'/home/[a-z]']
        needles = [*paths, '/home/']
        if login != 'root':
            generic.append(rf'(?:/|~){re.escape(login)}\b')
            needles += [f'/{login}', f'~{login}']
        self.patterns = [re.compile('|'.join(f'(?:{part})' for part in generic))]
        if private_reference is not None:
            self.patterns.append(private_reference)
        self.needles = [
            needle.encode(encoding) for needle in needles for encoding in ('utf-8', 'utf-16-le', 'utf-32-le')
        ]
        self.login_dropped = login == 'root'

    def text(self, findings: Findings, where: str, text: str) -> None:
        """Every line of a text, against every pattern."""

        for number, line in enumerate(text.splitlines(), start=1):
            for pattern in self.patterns:
                for match in pattern.finditer(line):
                    findings.add(f'{where}:{number}', match.group(0))

    def raw(self, findings: Findings, where: str, data: bytes) -> None:
        """A member's bytes as stored, against the generic names in three encodings."""

        for needle in self.needles:
            if data.find(needle) != -1:
                findings.add(f'{where}: its bytes', repr(needle))


def png_texts(data: bytes) -> list[str]:
    """Every text a PNG's tEXt, zTXt and iTXt chunks carry: each keyword and each value. ValueError if malformed."""

    if not data.startswith(PNG_SIGNATURE):
        raise ValueError('not a PNG')
    texts = []
    offset = len(PNG_SIGNATURE)
    while offset + 8 <= len(data):
        length, kind = struct.unpack('>I4s', data[offset : offset + 8])
        body = data[offset + 8 : offset + 8 + length]
        if len(body) != length:
            raise ValueError(f'a {kind!r} chunk runs past the end')
        keyword, _, rest = body.partition(b'\0')
        if kind == b'tEXt':
            texts += [keyword.decode('latin-1'), rest.decode('latin-1')]
        elif kind == b'zTXt':
            texts += [keyword.decode('latin-1'), zlib.decompress(rest[1:]).decode('latin-1')]
        elif kind == b'iTXt':
            compressed = rest[:1] == b'\1'
            language, _, rest = rest[2:].partition(b'\0')
            translated, _, value = rest.partition(b'\0')
            value = zlib.decompress(value) if compressed else value
            texts += [keyword.decode('latin-1'), language.decode('latin-1')]
            texts += [translated.decode('utf-8'), value.decode('utf-8')]
        offset += 12 + length
        if kind == b'IEND':
            break
    return texts


def scan_npz(scanner: Scanner, findings: Findings, where: str, source: Path | io.BytesIO) -> None:
    """A .npz's member names, and the text of every member of a string kind; kinds O and V are refused.

    Each member's header is read on its own, so an array of numbers is never
    decompressed.
    """

    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            scanner.text(findings, f'{where}: member name', info.filename)
            with archive.open(info) as handle:
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    header = np.lib.format.read_array_header_1_0(handle)
                elif version == (2, 0):
                    header = np.lib.format.read_array_header_2_0(handle)
                else:
                    findings.add(
                        f'{where}: {info.filename}', f'a .npy header of version {version}, which is not read', NPZ_FORM
                    )
                    continue
            kind = header[2].kind
            if kind in 'OV':
                findings.add(
                    f'{where}: {info.filename}', f'an array of kind {kind}, which cannot be read safely', NPZ_FORM
                )
            elif kind in 'US':
                with archive.open(info) as handle:
                    array = np.lib.format.read_array(handle, allow_pickle=False)
                values = [
                    value.decode('utf-8', 'replace') if isinstance(value, bytes) else str(value)
                    for value in array.ravel()
                ]
                scanner.text(findings, f'{where}: {info.filename}', '\n'.join(values))


def scan_mat(scanner: Scanner, findings: Findings, where: str, source: Path | io.BytesIO, header: bytes) -> None:
    """A .mat's header text, every object's name, every attribute, and the text of its provenance block.

    The forms admitted are the ones the MATLAB capture hook writes: datasets of
    a numeric or logical class, real or a compound of `real` and `imag`, with
    the attributes MAT_ATTRIBUTES, and one char dataset, the provenance block.
    An HDF5 group, a name beginning `#`, and any other attribute, class or type
    are refused.
    """

    import h5py

    scanner.text(findings, f'{where}: header', header[:116].decode('latin-1'))

    def attributes(name: str, attrs: h5py.AttributeManager) -> None:
        for key in sorted(attrs.keys()):
            scanner.text(findings, f'{where}: {name} attribute name', key)
            if key not in MAT_ATTRIBUTES:
                findings.add(f'{where}: {name}', f'the attribute {key!r}, which a capture does not write', MAT_FORM)
            value = attrs[key]
            text = value.decode('latin-1') if isinstance(value, bytes) else str(value)
            scanner.text(findings, f'{where}: {name} attribute {key}', text)

    def visit(name: str, item: object) -> None:
        scanner.text(findings, f'{where}: object name', name)
        if name.rsplit('/', 1)[-1].startswith('#'):
            findings.add(f'{where}: {name}', 'an object whose name begins #, which a capture does not write', MAT_FORM)
        if not isinstance(item, h5py.Dataset):
            findings.add(f'{where}: {name}', f'a {type(item).__name__}, which a capture does not write', MAT_FORM)
            return
        attributes(name, item.attrs)
        matlab_class = item.attrs.get('MATLAB_class', b'')
        matlab_class = matlab_class.decode('latin-1') if isinstance(matlab_class, bytes) else str(matlab_class)
        dtype = item.dtype
        if name == compare_corpus.PROVENANCE_KEY and matlab_class == 'char':
            scanner.text(findings, f'{where}: {name}', compare_corpus.decode_provenance(np.array(item)))
            return
        if matlab_class not in compare_corpus.MATLAB_CLASS_DTYPES:
            findings.add(
                f'{where}: {name}', f'the MATLAB class {matlab_class!r}, which a capture does not write', MAT_FORM
            )
        if dtype.names is not None:
            parts = dtype.names == ('real', 'imag') and all(dtype[part].kind in 'biuf' for part in dtype.names)
            if not parts:
                findings.add(f'{where}: {name}', f'the compound type {dtype}, which a capture does not write', MAT_FORM)
        elif dtype.kind not in 'biuf':
            findings.add(f'{where}: {name}', f'the type {dtype}, which a capture does not write', MAT_FORM)

    with h5py.File(source, 'r') as handle:
        attributes('/', handle.attrs)
        handle.visititems(visit)


def scan_binary(scanner: Scanner, findings: Findings, member: Member, data: bytes | None, raw: bool) -> None:
    """The text a binary member carries, from its bytes when the build pass read them, else from the file."""

    suffix = member.path.suffix
    source: Path | io.BytesIO = member.path if data is None else io.BytesIO(data)
    try:
        if suffix == '.png':
            for text in png_texts(member.path.read_bytes() if data is None else data):
                scanner.text(findings, f'{member.name}: a text chunk', text)
        elif suffix == '.npz':
            scan_npz(scanner, findings, member.name, source)
        elif suffix == '.mat':
            if data is None:
                with member.path.open('rb') as handle:
                    header = handle.read(128)
            else:
                header = data[:128]
            scan_mat(scanner, findings, member.name, source, header)
        else:
            findings.add(member.name, f'a {suffix} member, which no reader here knows', UNKNOWN_KIND)
    except Exception as error:
        findings.add(member.name, f'would not read: {compare_corpus.why_unreadable(error)}', UNREADABLE)
    if raw and data is not None and suffix in ('.mat', '.png'):
        scanner.raw(findings, member.name, data)


def rewrite(data: bytes, root: Path) -> tuple[bytes, bool]:
    """A text member with the repository's path written TOKEN where the path ends, and whether anything changed."""

    rewritten = data
    for path in spellings(root):
        rewritten = re.sub(re.escape(path.encode('utf-8')) + b'(?!' + NAME_CHARACTER + b')', TOKEN, rewritten)
    return rewritten, rewritten != data


def scan_text_member(scanner: Scanner, findings: Findings, member: Member, data: bytes, root: Path) -> bytes:
    """A text member's deposited bytes: rewritten, then read strictly as UTF-8 and scanned."""

    if TOKEN in data:
        findings.add(
            member.name,
            f'it holds {TOKEN.decode()} already, which a reader could not tell from the rule; a record unzipped '
            'holds it, and is never built into another',
            TOKEN_FOUND,
        )
    deposited, member.rewritten = rewrite(data, root)
    try:
        text = deposited.decode('utf-8')
    except UnicodeDecodeError as error:
        findings.add(member.name, f'not UTF-8: {error}', NOT_UTF8)
        return deposited
    scanner.text(findings, member.name, text)
    return deposited


def fingerprint_of(path: Path) -> tuple[int, ...]:
    """A file's identity and state, as `stat` gives it: device, inode, size, and the two times in nanoseconds."""

    return stat_fingerprint(os.stat(path))


def stat_fingerprint(status: os.stat_result) -> tuple[int, ...]:
    """The fields of a stat result a fingerprint holds."""

    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def read_member(path: Path) -> tuple[bytes, tuple[int, ...]]:
    """A member's bytes, read whole, and its fingerprint; OSError if the file changed or shrank while it was read."""

    before = fingerprint_of(path)
    with path.open('rb') as handle:
        opened = stat_fingerprint(os.fstat(handle.fileno()))
        data = handle.read()
        closed = stat_fingerprint(os.fstat(handle.fileno()))
    if opened != before or closed != before or len(data) != before[2]:
        raise OSError(f'{path} changed while it was read')
    return data, before


def provenance_of(data: bytes, suffix: str) -> tuple[str | None, str | None]:
    """A capture's provenance block, read from its bytes, as the comparison reads a file; or why it would not."""

    try:
        if suffix == '.npz':
            with np.load(io.BytesIO(data)) as handle:
                if compare_corpus.PROVENANCE_KEY not in handle.files:
                    return None, None
                return compare_corpus.decode_provenance(handle[compare_corpus.PROVENANCE_KEY]), None
        import h5py

        with h5py.File(io.BytesIO(data), 'r') as handle:
            if compare_corpus.PROVENANCE_KEY not in handle:
                return None, None
            return compare_corpus.decode_provenance(np.array(handle[compare_corpus.PROVENANCE_KEY])), None
    except Exception as error:
        return None, compare_corpus.why_unreadable(error)


def add_member(archive: zipfile.ZipFile, name: str, data: bytes, stored: bool) -> None:
    """Write one member: the fixed time and mode, its method, ZIP64 fields, in slices."""

    info = zipfile.ZipInfo(name, date_time=EPOCH)
    info.create_system = UNIX
    info.external_attr = MEMBER_MODE << 16
    info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    setattr(info, LEVEL_ATTRIBUTE, None if stored else LEVEL)
    info.file_size = len(data)
    view = memoryview(data)
    with archive.open(info, 'w', force_zip64=True) as handle:
        for start in range(0, len(view), SLICE):
            handle.write(view[start : start + SLICE])


def citation_lines(request: Request, doi: str | None) -> list[str]:
    """The lines that say where the deposit came from: the README carries them, and so does every archive's comment."""

    lines = []
    for citation in (request.harness, request.package):
        if citation.commit and citation.url:
            lines.append(f'- {citation.label}: {citation.url}, commit {citation.commit}')
        else:
            lines.append(f'- {citation.label}: not cited')
    lines.append(f'- this record: DOI {doi}' if doi else "- this record: its DOI is on the record's page")
    return lines


def archive_comment(archive: str, cited: list[str]) -> str:
    """What an archive says of itself: what it holds, where it unzips, where it came from, and its licence."""

    contents = [content for content in CONTENTS if content.deposited and content.archive == archive]
    lines = [f'{archive}, a file of the deposit of the published run of spintropy-capture.', '', 'It holds:']
    lines += [f'- {content.source}/: {content.what}' for content in contents]
    lines += [
        '',
        f'Unzip it with `unzip -n {archive}` at the root of a clone of the harness repository: each member lands',
        'at its path there, where the harness tools read it. MANIFEST.tsv in the record lists every member with',
        'its sha256.',
    ]
    if any(content.kind == 'text' for content in contents):
        lines += [
            '',
            'In its text files, every occurrence of the absolute path of the repository the run used, where that',
            f'path ends, is written {TOKEN.decode()}. No other byte differs from what the run left.',
        ]
    lines += ['', 'Where it came from:', *cited, '', 'Licence: CC BY 4.0 (LICENSE in the record).']
    return '\n'.join(lines) + '\n'


def write_manifest(path: Path, by_archive: dict[str, list[Member]]) -> None:
    """MANIFEST.tsv: a header, then one row per member, by archive and then by member."""

    rows = ['\t'.join(MANIFEST_COLUMNS)]
    for archive in sorted(by_archive):
        for member in by_archive[archive]:
            method = 'deflated' if member.content.kind == 'text' else 'stored'
            rewritten = 'yes' if member.rewritten else 'no'
            rows.append(f'{archive}\t{member.name}\t{member.size}\t{member.sha256}\t{method}\t{rewritten}')
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')


def counts(record: Record) -> list[str]:
    """Each arm's committed comparison, counted: rows, rows compared, captures with no partner, rows with none."""

    lines = [
        '| arm | rows | compared | a Python capture with no MATLAB partner | a MATLAB capture with no Python partner '
        '| no capture |',
        '|---|---|---|---|---|---|',
    ]
    for arm, label in ARMS.items():
        verdicts = record.verdicts[arm]
        if verdicts is None:
            lines.append(f'| {label} (`{arm}/`) | its table is not in the harness | | | | |')
            continue
        values = list(verdicts.values())
        compared = sum(1 for verdict in values if not verdict.startswith('MISSING('))
        python_only = values.count('MISSING(matlab)')
        matlab_only = values.count('MISSING(python)')
        neither = values.count('MISSING(python+matlab)')
        lines.append(f'| {label} (`{arm}/`) | {len(values)} | {compared} | {python_only} | {matlab_only} | {neither} |')
    return lines


def readme(
    request: Request,
    record: Record,
    by_archive: dict[str, list[Member]],
    sizes: dict[str, int],
    reasons: list[Reason],
    notes: list[str],
    scanned: list[str],
    cited: list[str],
) -> str:
    """The record's README.md: a draft's or a plan's banner and reasons first, then what the record is and holds.

    `scanned` is what a plan's scan found, each case as its kind and where it was read.
    """

    lines: list[str] = []
    if request.mode == 'draft':
        lines += [DRAFT_BANNER, '', 'This folder was built with problems a deposit for upload may not have:', '']
    elif request.mode == 'plan':
        lines += [
            PLAN_BANNER,
            '',
            'A plan writes no archive, scans no raw bytes of a .mat or .png member, hashes no binary member',
            '(`-` in MANIFEST.tsv) and checks none of the commits a deposit cites. It found:',
            '',
        ]
    if request.mode != 'final':
        for reason in reasons:
            lines.append(f'- {reason.title} ({len(reason.cases)}):')
            lines += [f'  - {case}' for case in reason.cases]
        lines += [f'- {case}' for case in scanned]
        if not reasons and not scanned:
            lines.append('- nothing a final build would refuse')
        lines.append('')

    lines += [
        '# The published run of spintropy-capture: its captures, figures and terminal output',
        '',
        "spintropy-capture is the harness that ran each example of MATLAB Spinach's example corpus under MATLAB",
        'Spinach and under Spintropy, its Python translation, captured the arrays each example declares as its',
        'result, and compared the two. This record holds what its published run left on its two arms, the CPU arm',
        '(`Validation/`) and the GPU arm (`ValidationGPU/`): the arrays each side returned, the figures each side',
        "drew, the two sides' figures side by side, and each run's terminal output. The comparison's tables, and the",
        'code that wrote everything here, are in the harness repository.',
        '',
        CITED,
        '',
        *cited,
        '',
        '## The files',
        '',
        '| file | members | bytes | stored | what it holds |',
        '|---|---|---|---|---|',
    ]
    for archive in archive_names():
        contents = [content for content in CONTENTS if content.deposited and content.archive == archive]
        method = 'deflated' if all(content.kind == 'text' for content in contents) else 'as is'
        if len({content.kind for content in contents}) > 1:
            method = 'text deflated, the rest as is'
        what = '; '.join(f'`{content.source}/`, {content.what}' for content in contents)
        size = f'{sizes[archive]:,}' if archive in sizes else '-'
        lines.append(f'| `{archive}` | {len(by_archive[archive]):,} | {size} | {method} | {what} |')
    lines += [
        '| `README.md` | | | | this file |',
        '| `LICENSE` | | | | the licence, Creative Commons Attribution 4.0 International |',
        '| `MANIFEST.tsv` | | | | every member of every archive: `archive`, `member`, `bytes`, `sha256`, `method`, '
        '`rewritten` |',
        '| `MD5SUMS`, `SHA256SUMS` | | | | the checksums of the other eight files |',
        '',
        '## How to use it',
        '',
        '1. Clone the harness repository at the commit above, and link a checkout of the package at the commit above',
        '   at its `src`, as the harness README\'s "Setup" says.',
        '2. Unzip each archive at the root of that clone, with `unzip -n <archive>`. Every member lands at the path',
        "   the harness's tools read, and `-n` never replaces a file the clone already has.",
        '3. `MANIFEST.tsv` lists every member with its size and sha256.',
        '',
        '## What was changed: one rule',
        '',
        'In the text files (`Validation/python-text/`, `Validation/matlab-text/` and their `ValidationGPU/`',
        'counterparts), every occurrence of the absolute path of the repository the run used, where that path ends',
        '(the next character is not a letter, a digit, `_`, `.` or `-`), is written `<REPOSITORY>`. No other byte',
        'of any file differs from what the run left. Every member is dated 1980-01-01 00:00:00 and has the mode',
        "0644: the harness's runtime tables date each run.",
        '',
        'The files are as they stood when this build ended. The figures and the terminal output carry no record of',
        "their source: the build checks their names against the harness's roster, and nothing more.",
        '',
        '## The counts',
        '',
        "From the harness's comparison tables at the commit above:",
        '',
        *counts(record),
        '',
        '## Not in this record',
        '',
        "- the runs' logs and ledgers;",
        '- the earlier generations of the captures, which later runs replaced;',
    ]
    lines += [f'- {content.what}: {content.reason};' for content in CONTENTS if not content.deposited]
    lines += [f'- {note};' for note in notes]
    lines += [
        '',
        '## Licence, checking, citing',
        '',
        'The record is released under the Creative Commons Attribution 4.0 International licence. `LICENSE` is its',
        'legal code, as Creative Commons publishes it.',
        '',
        'Check a download with `md5sum -c MD5SUMS` and `sha256sum -c SHA256SUMS` in its folder, or with',
        '`.venv/bin/python scripts/make_zenodo_tree.py --verify <folder>` in a clone of the harness, which also',
        'checks every member of every archive against `MANIFEST.tsv`.',
        '',
        'Cite this record by its DOI and, once it is published, the paper that reports the comparison.',
        '',
        '## How it was built',
        '',
        'By `scripts/make_zenodo_tree.py` of the harness repository, at the commit above, with Python',
        f"{platform.python_version()}'s `zipfile` and zlib {zlib.ZLIB_RUNTIME_VERSION}. The archives stored as they",
        'are come out byte for byte from the same members under any zlib; a deflated member, byte for byte under',
        "the same zlib; every member's bytes, which `MANIFEST.tsv` hashes, everywhere.",
    ]
    return '\n'.join(lines) + '\n'


def remove_staging(staging: Path) -> str | None:
    """Remove a staging folder that holds only a build's own files; otherwise leave it, and say why."""

    if not staging.is_dir():
        return None
    if not staging_is_ours(staging):
        return f'{staging} holds something no build writes, and was left as it is'
    for entry in os.scandir(staging):
        os.unlink(entry.path)
    os.rmdir(staging)
    return None


def swap(destination: Path, staging: Path) -> None:
    """Replace the deposit's files with the staged ones: the old checksum files first, SHA256SUMS last.

    At every moment either there is no SHA256SUMS or the folder is a whole
    deposit. Only regular files with the deposit's names are removed.
    """

    names = deposit_names()
    old = [name for name in ('SHA256SUMS', 'MD5SUMS', *names) if (destination / name).is_file()]
    for name in dict.fromkeys(old):
        if stat.S_ISREG(os.lstat(destination / name).st_mode):
            os.unlink(destination / name)
    for name in [*WRITTEN, *archive_names(), 'MD5SUMS', 'SHA256SUMS']:
        os.replace(staging / name, destination / name)
    os.rmdir(staging)


def end_check(
    request: Request, by_archive: dict[str, list[Member]], strays: list[str], tables: dict[str, bytes | None]
) -> list[str]:
    """Whether everything is still what the build read: the folders' names, each member's `stat` and bytes, the tables.

    The tables are compared with their bytes as the build first read them, so
    a draft built from tables that differ from the export commit is not
    refused for that, and a table that changes while any build runs is.
    """

    problems = []
    again, strays_again = list_all(request.root)
    before = {member.name for members in by_archive.values() for member in members}
    after = {member.name for members in again.values() for member in members}
    if before != after or strays != strays_again:
        changed = sorted(before ^ after) + sorted(set(strays) ^ set(strays_again))
        problems.append(f'the source folders changed while the build ran: {changed[:20]}')
    for members in by_archive.values():
        for member in members:
            if fingerprint_of(member.path) != member.fingerprint:
                problems.append(f'{member.name} changed after it was read: its stat differs')
                continue
            if compare_corpus.sha256_of(member.path) != member.original_sha256:
                problems.append(f'{member.name} changed after it was read: its bytes differ')
    again_tables = table_bytes(request.root)
    problems += [
        f'a table changed while the build ran: {path}' for path in TABLES if again_tables[path] != tables[path]
    ]
    return problems


def survey(
    request: Request, scanner: Scanner, findings: Findings, deep: bool
) -> tuple[dict[str, list[Member]], list[str], list[Capture], Record, dict[str, bytes | None]]:
    """The members, the strays, the captures' provenance and the tables, by partial reads; with `deep`, a plan's scans.

    The tables are read first, so that a table written while the members are
    listed and read is one the end check finds changed.
    """

    tables = table_bytes(request.root)
    by_archive, strays = list_all(request.root)
    captures = []
    for members in by_archive.values():
        for member in members:
            scanner.text(findings, f'{member.name}: its name', member.name)
            side = side_of(member.content)
            if side is not None:
                block, failure = compare_corpus.read_provenance_guarded(member.path)
                stem = member.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                captures.append(Capture(member.content.arm, side, stem, block, failure))
            if not deep:
                continue
            if member.content.kind == 'text':
                deposited = scan_text_member(scanner, findings, member, member.path.read_bytes(), request.root)
                member.size = len(deposited)
                member.sha256 = hashlib.sha256(deposited).hexdigest()
            else:
                scan_binary(scanner, findings, member, None, raw=False)
    return by_archive, strays, captures, read_record(request), tables


def build_pass(
    request: Request,
    scanner: Scanner,
    findings: Findings,
    by_archive: dict[str, list[Member]],
    staging: Path,
    cited: list[str],
) -> tuple[list[Capture], list[str]]:
    """Read each member once, whole; check, hash and archive it from that one buffer. Returns captures and failures."""

    captures = []
    failures = []
    for archive in archive_names():
        print(f'  {archive}: {len(by_archive[archive])} member(s) ...', flush=True)
        with zipfile.ZipFile(staging / archive, 'x', allowZip64=True) as handle:
            for member in by_archive[archive]:
                try:
                    data, member.fingerprint = read_member(member.path)
                except OSError as error:
                    failures.append(f'{member.name} would not read: {error}')
                    continue
                member.size = len(data)
                member.original_sha256 = hashlib.sha256(data).hexdigest()
                side = side_of(member.content)
                if side is not None:
                    block, failure = provenance_of(data, member.path.suffix)
                    stem = member.name.rsplit('/', 1)[-1].rsplit('.', 1)[0]
                    captures.append(Capture(member.content.arm, side, stem, block, failure))
                scanner.text(findings, f'{member.name}: its name', member.name)
                if member.content.kind == 'text':
                    deposited = scan_text_member(scanner, findings, member, data, request.root)
                else:
                    scan_binary(scanner, findings, member, data, raw=True)
                    deposited = data
                member.size = len(deposited)
                # A binary member is deposited as it was read, so its two hashes are one
                rewritten = deposited is not data
                member.sha256 = hashlib.sha256(deposited).hexdigest() if rewritten else member.original_sha256
                add_member(handle, member.name, deposited, stored=member.content.kind != 'text')
                del data, deposited
            handle.comment = archive_comment(archive, cited).encode('utf-8')
    return captures, failures


def report_scan(findings: Findings) -> list[str]:
    """Print every finding of the scan, with what was read; return each as a failure, its kind and where, no match."""

    for where, matched, _ in findings.cases:
        print(f'      {where}: {matched}')
    return [f'{kind}, at {where}' for where, _, kind in findings.cases]


def build(request: Request) -> list[str]:
    """Build the deposit the request asks for. Returns the failures: an empty list is a build that was made."""

    problems = preflight(request.root, request.destination, request.mode, request.force, request.scratch)
    if problems:
        return problems
    scanner = Scanner(request.root, request.private_reference)
    if scanner.login_dropped:
        print('  the login is root, which every MATLAB scratch path names: the login is not searched for')
    findings = Findings()
    doi, _ = read_doi(request.readme)
    cited = citation_lines(request, doi)

    # A plan is the survey, with the text rewritten and scanned and the binary members' text read in place
    print(f'  survey of {request.root}, export commit {request.source[:12]} ...', flush=True)
    by_archive, strays, captures, record, tables = survey(request, scanner, findings, deep=request.mode == 'plan')
    reasons, notes = consistency(request, record, by_archive, captures, strays, tables)
    for reason in reasons:
        print(f'  {reason.title}: {len(reason.cases)}')
        for case in reason.cases[:20]:
            print(f'      {case}')
        if len(reason.cases) > 20:
            print(f'      ... and {len(reason.cases) - 20} more')
    if request.mode == 'plan':
        scanned = report_scan(findings)
        request.destination.mkdir(parents=True, exist_ok=True)
        text = readme(request, record, by_archive, {}, reasons, notes, scanned, cited)
        (request.destination / 'README.md').write_text(text, encoding='utf-8')
        write_manifest(request.destination / 'MANIFEST.tsv', by_archive)
        print(f'  the plan is in {request.destination}')
        return [f'{reason.title}: {len(reason.cases)}' for reason in reasons] + scanned
    if request.mode == 'final' and reasons:
        return [f'{reason.title}: {len(reason.cases)}' for reason in reasons] + report_scan(findings)

    # The build pass: every member read once, and checked, hashed and archived from that one buffer
    legal = (request.root / LEGAL_CODE).read_bytes()
    if hashlib.sha256(legal).hexdigest() != LEGAL_CODE_SHA256:
        return [f'{LEGAL_CODE} is not the legal code it was taken as: its sha256 differs']
    staging = request.destination / STAGING
    if staging.exists() and request.force:
        left = remove_staging(staging)
        if left:
            return [left]
    # Made only if it is not there, so that two builds can never share one
    try:
        staging.mkdir()
    except FileExistsError:
        return [f'{staging} exists: another build is running, or one did not finish']
    findings = Findings()
    try:
        captures, failures = build_pass(request, scanner, findings, by_archive, staging, cited)
        reasons, notes = consistency(request, record, by_archive, captures, strays, tables)
        sizes = {archive: (staging / archive).stat().st_size for archive in archive_names()}
        text = readme(request, record, by_archive, sizes, reasons, notes, [], cited)
        (staging / 'README.md').write_text(text, encoding='utf-8')
        (staging / 'LICENSE').write_bytes(legal)
        write_manifest(staging / 'MANIFEST.tsv', by_archive)

        # What the build wrote is read like what it copied
        for name in ('README.md', 'MANIFEST.tsv'):
            scanner.text(findings, name, (staging / name).read_text(encoding='utf-8'))
        for archive in archive_names():
            with zipfile.ZipFile(staging / archive) as handle:
                scanner.text(findings, f'{archive}: its comment', handle.comment.decode('utf-8'))
        listed = sorted([*WRITTEN, *archive_names()])
        digests = {name: digests_of(staging / name) for name in listed}
        (staging / 'MD5SUMS').write_text(''.join(f'{digests[name][1]}  {name}\n' for name in listed), encoding='utf-8')
        sums = ''.join(f'{digests[name][0]}  {name}\n' for name in listed)
        (staging / 'SHA256SUMS').write_text(sums, encoding='utf-8')
        for name in SUMS:
            scanner.text(findings, name, (staging / name).read_text(encoding='utf-8'))

        # Zenodo's limit on a record's bytes, over every file the record would list, the checksum files included
        total = sum((staging / name).stat().st_size for name in [*listed, *SUMS])
        if total > ZENODO_BYTES:
            failures.append(f'the deposit is {total:,} bytes, more than the {ZENODO_BYTES:,} a Zenodo record takes')

        if request.mode == 'final':
            failures += [f'{reason.title}: {len(reason.cases)}' for reason in reasons]
            for reason in reasons:
                print(f'  {reason.title}: {len(reason.cases)}')
        failures += report_scan(findings)
        if not failures:
            print('  the end check: every member read again ...', flush=True)
            failures += end_check(request, by_archive, strays, tables)
    except BaseException:
        remove_staging(staging)
        raise
    if failures:
        left = remove_staging(staging)
        return failures + ([left] if left else [])
    swap(request.destination, staging)
    print(f'  {request.mode} deposit built in {request.destination}: {len(listed) + len(SUMS)} files')
    for name in listed:
        print(f'      {digests[name][1]}  {name}')
    return []


def cited_from_readme(text: str) -> list[str]:
    """The citation lines a deposit's README carries under CITED."""

    lines = text.splitlines()
    if CITED not in lines:
        return []
    start = lines.index(CITED) + 1
    found = []
    for line in lines[start:]:
        if line.startswith('## '):
            break
        if line.startswith('- '):
            found.append(line)
    return found


def check_archive(path: Path, rows: list[list[str]], cited: list[str]) -> list[str]:
    """One archive against its rows of MANIFEST.tsv: its comment, its members in order, and each one's fields and bytes.

    Python's zipfile checks each member's CRC-32 as it reads it, and raises on a mismatch.
    """

    problems = []
    with zipfile.ZipFile(path) as handle:
        if handle.comment.decode('utf-8', 'replace') != archive_comment(path.name, cited):
            problems.append(f'{path.name}: its comment is not the one the builder writes')
        infos = handle.infolist()
        if [info.filename for info in infos] != [row[1] for row in rows]:
            return problems + [f'{path.name}: its members are not the ones MANIFEST.tsv lists, in its order']
        for info, row in zip(infos, rows):
            method = zipfile.ZIP_DEFLATED if row[4] == 'deflated' else zipfile.ZIP_STORED
            fixed = info.date_time == EPOCH and info.external_attr >> 16 == MEMBER_MODE
            fixed = fixed and info.create_system == UNIX and not info.is_dir()
            if not fixed or info.compress_type != method or info.file_size != int(row[2]):
                problems.append(f'{path.name}: {info.filename}: its time, mode, method or size is not the listed one')
                continue
            digest = hashlib.sha256()
            with handle.open(info) as member:
                for chunk in iter(lambda: member.read(SLICE), b''):
                    digest.update(chunk)
            if digest.hexdigest() != row[3]:
                problems.append(f'{path.name}: {info.filename}: its sha256 differs from MANIFEST.tsv')
    return problems


def verify(directory: Path) -> int:
    """Check a deposit as a downloaded record would be checked: the files, their checksums, and every member.

    Exit 0 for a whole final deposit, 3 for a whole draft, 1 for any mismatch,
    2 for a folder that is no deposit.
    """

    if not (directory / 'SHA256SUMS').is_file():
        print(f'{directory}: no SHA256SUMS, so no deposit')
        return EXIT_NOTHING
    problems = []
    try:
        listed = read_sums(directory / 'SHA256SUMS')
        listed_md5 = read_sums(directory / 'MD5SUMS')
    except (ValueError, OSError) as error:
        print(f'{directory}: {error}')
        return EXIT_REFUSED

    # The folder holds the listed files and the two checksum files, each a regular file, and nothing else
    expected = set(listed) | set(SUMS)
    for entry in sorted(os.scandir(directory), key=lambda entry: entry.name):
        if entry.name not in expected:
            problems.append(f'{entry.name}: not listed in SHA256SUMS')
        elif not stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode):
            problems.append(f'{entry.name}: not a regular file')
    if set(listed_md5) != set(listed):
        problems.append('MD5SUMS and SHA256SUMS list different files')
    for name in sorted(set(listed) - {entry.name for entry in os.scandir(directory)}):
        problems.append(f'{name}: listed but absent')
    for name in sorted(set(WRITTEN) - set(listed)):
        problems.append(f'{name}: every deposit holds it, and SHA256SUMS does not list it')
    if problems:
        for problem in problems:
            print(f'  {problem}')
        return EXIT_REFUSED

    # Each file against both checksum files, from one read; the licence against the legal code the builder deposits
    for name, digest in sorted(listed.items()):
        sha256, md5 = digests_of(directory / name)
        if sha256 != digest or md5 != listed_md5.get(name):
            problems.append(f'{name}: its checksum differs from the one listed')
        if name == 'LICENSE' and sha256 != LEGAL_CODE_SHA256:
            problems.append(f'LICENSE: not the legal code {LEGAL_CODE} holds')

    # Each archive against the manifest: its members in order, each one's method, size, sha256, time and mode
    manifest: dict[str, list[list[str]]] = {}
    try:
        lines = (directory / 'MANIFEST.tsv').read_text(encoding='utf-8').splitlines()
        text = (directory / 'README.md').read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as error:
        print(f'  would not read: {compare_corpus.why_unreadable(error)}')
        return EXIT_REFUSED
    if not lines or lines[0] != '\t'.join(MANIFEST_COLUMNS):
        problems.append('MANIFEST.tsv: its first line is not the header the builder writes')
    for number, line in enumerate(lines[1:], start=2):
        fields = line.split('\t')
        if len(fields) != len(MANIFEST_COLUMNS) or not fields[2].isdigit():
            problems.append(f'MANIFEST.tsv:{number}: not a row the builder writes')
            continue
        manifest.setdefault(fields[0], []).append(fields)
    cited = cited_from_readme(text)
    archives = sorted(name for name in listed if name.endswith('.zip'))
    if archives != sorted(manifest) or archives != archive_names():
        problems.append(f'the archives {archives} are not the ones MANIFEST.tsv and the builder name')
    for archive in archives:
        try:
            problems += check_archive(directory / archive, manifest.get(archive, []), cited)
        except (zipfile.BadZipFile, zlib.error, OSError, EOFError, ValueError) as error:
            problems.append(f'{archive}: would not read: {compare_corpus.why_unreadable(error)}')
    for problem in problems:
        print(f'  {problem}')
    print('MD5SUMS, to compare with the MD5 Zenodo shows for each file:')
    print((directory / 'MD5SUMS').read_text(encoding='utf-8'), end='')
    if problems:
        return EXIT_REFUSED
    draft = bool(text) and text.splitlines()[0] == DRAFT_BANNER
    print(f'{directory}: a whole {"draft, NOT FOR UPLOAD" if draft else "deposit"}')
    return EXIT_DRAFT if draft else EXIT_OK


def tracks_package(root: Path) -> bool:
    """Whether this checkout tracks the package's examples, as the repository the harness is exported from does."""

    result = subprocess.run(
        ['git', 'ls-files', '--error-unmatch', '--', PYTHON_EXAMPLES], cwd=root, capture_output=True, text=True
    )
    return result.returncode == 0


def remote_citation(label: str, repository: Path, paths: list[str]) -> Citation:
    """HEAD, the one remote's https URL, and why it cannot be cited: no such URL, or edits under paths.

    The reasons name neither the repository's path nor its remote's URL: a
    draft's README lists them, and is scanned like every file it holds.
    """

    problems = []
    commit = git(repository, 'rev-parse', 'HEAD').strip()
    remotes = git(repository, 'remote').split()
    url = None
    if len(remotes) != 1:
        problems.append(f'it has {len(remotes)} remotes, not the one a reader clones from')
    else:
        url = git(repository, 'remote', 'get-url', remotes[0]).strip()
        if not url.startswith('https://'):
            problems.append('its remote is not an https URL, which a reader can clone: give it one')
            url = None
    edited = git(repository, 'status', '--porcelain', '--', *paths).splitlines()
    if edited:
        problems.append(f'it differs from its HEAD under what the build reads: {edited[:5]}')
    return Citation(label, commit, url, tuple(problems))


def clone_request(root: Path, mode: str, force: bool) -> Request:
    """The request a clone of the harness makes of itself: its HEAD, the package linked at src, their remotes."""

    examples = (root / PYTHON_EXAMPLES).resolve()
    if not examples.is_dir():
        raise SystemExit(f'{root / PYTHON_EXAMPLES} does not exist: link the package at src, as the README says')
    package = Path(git(examples, 'rev-parse', '--show-toplevel').strip())
    prefix = examples.relative_to(package.resolve()).as_posix()
    source = git(root, 'rev-parse', 'HEAD').strip()
    readme_text = blobs(root, source, ['README.md'])['README.md'] or b''
    destination = root / 'tmp' / PLAN if mode == 'plan' else root / DEPOSIT
    return Request(
        root=root,
        source=source,
        destination=destination,
        mode=mode,
        private_reference=None,
        harness=remote_citation('harness repository', root, [ROSTER, MATLAB_COPIES]),
        package=remote_citation('package', package, [prefix]),
        readme=readme_text.decode('utf-8'),
        force=force,
        python_repository=package,
        python_commit=git(package, 'rev-parse', 'HEAD').strip(),
        python_examples=prefix,
        undated_arm_is_a_note=True,
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--draft', action='store_true', help='build a draft: every reason reported, none refusing')
    modes.add_argument('--plan', action='store_true', help='the checks alone, into tmp/zenodo-plan/; no archive')
    modes.add_argument('--verify', nargs='?', const=str(ROOT / DEPOSIT), metavar='DIR', help='check a deposit')
    parser.add_argument('--force', action='store_true', help='replace a Zenodo/ whose files no build left')
    args = parser.parse_args(arguments)

    refused = job_refusal()
    if refused:
        print(f'refusing: {refused}')
        return EXIT_REFUSED
    if args.force and (args.verify is not None or args.plan):
        parser.error('--force replaces a deposit; --verify and --plan write none')
    if args.verify is not None:
        return verify(Path(args.verify))
    if tracks_package(ROOT):
        print(
            'refusing: this checkout tracks the package itself. Build the deposit with the tool that exports the '
            'harness, which passes it the commits to cite; here, only --verify runs.'
        )
        return EXIT_REFUSED
    missing = nothing_to_deposit(ROOT)
    if missing:
        print(missing)
        return EXIT_NOTHING
    mode = 'draft' if args.draft else 'plan' if args.plan else 'final'
    failures = build(clone_request(ROOT, mode, args.force))
    if failures:
        print(f'\nFAIL ({len(failures)}):')
        for failure in failures:
            print(f'  {failure}')
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == '__main__':
    sys.exit(main())
