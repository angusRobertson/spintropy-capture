"""Add `spinach_capture(...)` to examples, on both sides, in reviewable batches.

Reads `Validation/corpus/capture_keys.tsv` -- which says what each example
declares as its result -- and `Validation/corpus/capture_points.tsv`, which
names the function the call goes in for the few examples where that is not
the default, and writes the calls:

    src/spintropy/examples/<path>.py        edited in place
    Validation/matlab-examples/<path>.m     generated from Spinach-main-live/

    .venv/bin/python scripts/instrument_examples.py plan  BATCH   # dry run
    .venv/bin/python scripts/instrument_examples.py apply BATCH   # write
    .venv/bin/python scripts/instrument_examples.py stage DEST [--pristine]       # a run's template
    .venv/bin/python scripts/instrument_examples.py workdir TEMPLATE REL_M DEST   # one example's working root
    .venv/bin/python scripts/instrument_examples.py status        # coverage
    .venv/bin/python scripts/instrument_examples.py verify [--all]  # copies vs upstream; --all lists past the first 20

BATCH is a plain-text file of roster paths, one per line: the FIRST column of
`Validation/corpus/roster.txt` alone, with everything after a `#` ignored. The
roster itself is not a valid BATCH, because `read_batch` takes each line whole
and a two-column line names no row of the manifest. A batch is reviewable in a
diff and can be hand-edited before it touches a single file.
`scripts/capture_batches.py` generates them by tier.

WHY THE MATLAB SIDE IS A GENERATED COPY. `Spinach-main-live/` is the reference the
port is diffed against and is never edited. The comparison therefore runs an
instrumented copy under `Validation/matlab-examples/`, carrying the same call
with the same key names. The copies are tracked and ship with the harness, so a
capture needs no `apply` first; `apply` rebuilds a copy from the reference
example. Regenerating a copy is idempotent: it is rebuilt from the pristine
`.m` every time, so a re-run cannot accumulate duplicate calls.

WHY THE PYTHON SIDE IS EDITED IN PLACE. It is the port, and the capture call is
part of it. `spinach_capture` is a no-op unless SPINTROPY_CAPTURE names a
destination, so an instrumented example behaves exactly as it did before in
every ordinary use.

IDEMPOTENT ON BOTH SIDES. An example that already has a capture call is
skipped, not given a second one. Re-running after adding examples to a batch
is safe.

WHY `verify` EXISTS. A generated copy is a snapshot of three inputs -- the
pristine `.m`, the manifest's key list and the example's capture point -- and
NOTHING on disk records which generation of any of them it came from. When upstream syncs, the copy goes stale and
nothing notices: it is still valid MATLAB, still carries a capture call, still
runs, and still books a verdict in the parity table -- against code the port
stopped being compared to. mtime cannot stand in for the missing record: a
rename of the project rewrites every source mtime without changing a line.

THE CHECK IS EXACT, NOT A HEURISTIC, and that is what the split below buys.
Rendering an instrumented copy is a PURE FUNCTION of (pristine bytes, key
list, capture function): `render_matlab` computes the text and
`instrument_matlab` writes it, so
`verify` re-renders every tracked copy IN MEMORY through the same function and
compares bytes. There is no second implementation to disagree with the first,
no tolerance to tune and no false positive to explain away -- a difference is
drift, and a reader can act on it without re-deriving anything. Nothing is
written: `verify` opens files and prints.

THE PYTHON SIDE DECIDES WHAT THE MATLAB SIDE RECORDS, which is the coupling
behind the oddest-looking verdict this script emits. `keys_in_scope` parses the
PYTHON example to work out which declared keys exist where the call lands, and
the MATLAB copy is rendered from that same filtered list -- so an ordinary edit
to a `.py` file changes what MATLAB would capture, with nobody touching a `.m`.

WHERE THE CALL GOES, ON EACH SIDE. In the Python example, at the end of the
top-level `def` named after the file (`example_function`). In the MATLAB copy,
before the closing `end` of the file's first column-0 `function`, the one MATLAB
runs and the one named after the file in every copy (`render_matlab`). An
example whose result exists only inside a helper has a row in
`Validation/corpus/capture_points.tsv` that names the function for each side
instead (`capture_point`), and `apply` and `verify` both read it from there. On
the Python side a function that ends in a `return` or a `raise` is refused,
since a call after it would never run (`instrument_python`), and a row that
fails on either side has neither side written (`run`).

A KEY IS A VARIABLE, A FIELD OF ONE OR AN ELEMENT OF A CELL ARRAY: a name
followed by any number of 1-based cell indices `{k}` and fields `.field`
(`key_parts`). `answers{2}.obs` is captured on both sides under the generated
name `answers_2_obs`, and is `answers[1]['obs']` in Python.

A RESULT THE .m NEVER NAMES CAN BE BOUND IN THE COPY. A key names a variable,
so a result the `.m` builds inline, `disp(full(relaxation(spin_system)));`, has
none to name. A row of `Validation/corpus/capture_bindings.tsv` gives the
example a name and the MATLAB expression to bind to it, and the copy then
carries one line, `R=relaxation(spin_system);`, in a block of its own just
above the capture block, where the call captures `R` like any other variable.
The pristine lines of the `.m` are untouched, and the expression is evaluated
a second time, so it must be cheap and must give the same value twice: a
binding is refused for a name no declared key captures, and for a name the
`.m` already assigns (`check_bindings`). The Python example binds the same
name itself. Where the result is several outputs of one call, the row's name is
a bracketed list, `[r1,r2]`, with `~` for an output nothing captures, and the
line reads `[r1,r2]=relaxan(spin_system);` (`binding_names`).

EVERY CAUSE IS REPORTED, NEVER THE FIRST ONE FOUND. A drifted copy can be wrong
in more than one way at once -- an uninstrumentable insertion point AND a
pristine `.m` that moved underneath it -- and a reader who repairs only the
verdict they were shown repairs half of what is wrong. `drift_causes` collects
every cause the bytes can establish, `join_causes` numbers them when there is
more than one, and a single line therefore MEANS a single cause. Where two
causes cannot be separated on disk it says NOT SEPARATED rather than choosing.

ONE UNREADABLE FILE COSTS ITSELF A VERDICT, NOT THE WHOLE RUN. Every per-file
read goes through `read_guarded`, so an entry that will not open is named,
given a reason and bucketed -- the sibling gate `scripts/compare_corpus.py`
guards its own per-file reads for the same reason, and two gates on the same
tree should not fail differently. Unguarded, a directory named `x.m` under
`Validation/matlab-examples/` is returned by `rglob('*.m')`,
`read_text(errors='replace')` raises `IsADirectoryError`, and `verify` prints
nothing and returns no exit code at all. `errors='replace'` covers undecodable
bytes; it does not cover I/O.

AND IT CLAIMS ONLY WHAT IT MEASURES ABOUT UPSTREAM. `_baseline_relation` asks
git -- `merge-base --is-ancestor`, run both ways -- and names which of five
states holds: the generation IS the recorded baseline, is an ANCESTOR of it, is
a DESCENDANT of it, is NEITHER, or the relation is UNMEASURED because git could
not answer. "No baseline recorded" is a sixth state and is said as such.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from corpus import m_paths, read_roster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'
LIVE = ROOT / 'Spinach-main-live'
REFERENCE = LIVE / 'examples'
GENERATED = ROOT / 'Validation' / 'matlab-examples'
KEYS = ROOT / 'Validation' / 'corpus' / 'capture_keys.tsv'
CAPTURE_POINTS = ROOT / 'Validation' / 'corpus' / 'capture_points.tsv'
BASELINE = ROOT / 'Validation' / 'upstream_baseline.txt'

MARK = 'spinach_capture'

# The three comment lines every generated copy carries above its capture call.
# Hoisted out of the renderer because `verify` finds the block by them, and a
# literal spelled out in two places is a literal that will differ in one of
# them the first time anyone edits the wording.
BLOCK_HEADER = (
    '% Parity capture -- generated by scripts/instrument_examples.py',
    '% from Validation/corpus/capture_keys.tsv. Do not hand-edit; this',
    '% file is rebuilt from the pristine .m on every run.',
)

# How many copies of one verdict `verify` names before it stops and counts.
# The copies number in the hundreds; a report that prints them all is a report nobody reads.
LIST_CAP = 20

# How far back through upstream's own history `verify` looks for the generation
# a drifted copy was made from. Bounded because it is one `git show` per commit;
# the deepest match measured was the 4th commit back
HISTORY_CAP = 25

# The column the detail line under a verdict is printed at. Named rather than
# repeated, because the multi-cause form continues onto further lines and has to
# line up with the first one.
DETAIL_INDENT = ' ' * 16

# The capture-point table's header, checked before any of its rows is read.
CAPTURE_POINTS_HEADER = ('example', 'python_function', 'matlab_function', 'why')

# The results a copy binds to a name of its own, because the .m gives them none
CAPTURE_BINDINGS = ROOT / 'Validation' / 'corpus' / 'capture_bindings.tsv'
CAPTURE_BINDINGS_HEADER = ('example', 'name', 'matlab_expression', 'why')

# The three comment lines a copy carries above the lines that bind such results
BINDING_HEADER = (
    '% Parity binding -- generated by scripts/instrument_examples.py',
    '% from Validation/corpus/capture_bindings.tsv: the .m gives this result',
    '% no name, so the copy binds one for the capture below.',
)

# A MATLAB name, of a variable, a field or a function: a letter, then letters, digits and underscores.
MATLAB_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_]*')

# A capture key: a name, then any number of cell indices `{k}` (k a positive integer without a
# leading zero) and fields `.field`. See `key_parts`.
KEY_GRAMMAR = re.compile(r'(?P<base>[A-Za-z][A-Za-z0-9_]*)(?:\{[1-9][0-9]*\}|\.[A-Za-z][A-Za-z0-9_]*)*')

# One accessor of a key KEY_GRAMMAR accepts: a cell index (group 1) or a field (group 2).
KEY_ACCESSOR = re.compile(r'\{([1-9][0-9]*)\}|\.([A-Za-z][A-Za-z0-9_]*)')

# A MATLAB `function` line at column 0, which no other function encloses.
FUNCTION_LINE = re.compile(r'^function\b')

# The name a column-0 `function` line declares, after any outputs: `function [a,b]=name(x)` gives name.
FUNCTION_NAME = re.compile(r'^function\s*(?:\[[^\]]*\]\s*=\s*|[A-Za-z]\w*\s*=\s*)?([A-Za-z]\w*)')

# A line that is `end` alone, the only kind of line the capture block is put before.
END_LINE = re.compile(r'^\s*end\s*$')


class KeyGrammarError(ValueError):
    """A declared key `apply` cannot render: outside the key grammar, or one generated name for two keys."""


# A binding's left-hand side that takes several outputs: names and ~ placeholders, comma-separated, in brackets
BINDING_LIST = re.compile(r'\[\s*(?:[A-Za-z][A-Za-z0-9_]*|~)(?:\s*,\s*(?:[A-Za-z][A-Za-z0-9_]*|~))*\s*\]')


class BindingError(ValueError):
    """A row of capture_bindings.tsv that the copy cannot carry: `check_bindings` says which and why."""


class InsertionPointError(ValueError):
    """A pristine `.m` with no line the capture block can go before, for the function it is meant for."""


class CapturePoint(NamedTuple):
    """Where one example's capture call goes, on each side. None is that side's default."""

    python_function: str | None
    matlab_function: str | None


def manifest() -> dict[str, dict[str, str]]:
    """The rows of capture_keys.tsv by example; a missing table stops the run."""
    if not KEYS.exists():
        raise SystemExit(f'{KEYS.relative_to(ROOT)} does not exist -- run `scripts/capture_keys.py build` first.')
    lines = KEYS.read_text().splitlines()
    head = lines[0].split('\t')
    rows = {}
    for ln in lines[1:]:
        if not ln.strip():
            continue
        row = dict(zip(head, ln.split('\t')))
        rows[row['example']] = row
    return rows


def capture_points() -> dict[str, CapturePoint]:
    """Validation/corpus/capture_points.tsv, by example: the calls that do not go in the default function.

    Read whole on every call and never cached, so `apply` and `verify` read the
    table as it stands, and a test that points CAPTURE_POINTS elsewhere is
    obeyed. A missing or malformed table stops the run before anything is
    written or judged: a row passed over in silence would put its example's
    call back in the default function, where the keys it was written for need
    not exist.
    """
    if not CAPTURE_POINTS.exists():
        raise SystemExit(f'{CAPTURE_POINTS} does not exist; it is tracked, and `apply` and `verify` read it.')
    lines = CAPTURE_POINTS.read_text().splitlines()

    # Refuse any header but the four columns, which would put every field of every row in the wrong place
    if not lines or tuple(lines[0].split('\t')) != CAPTURE_POINTS_HEADER:
        raise SystemExit(f'{CAPTURE_POINTS}: the first line must be the header {" TAB ".join(CAPTURE_POINTS_HEADER)}')

    points: dict[str, CapturePoint] = {}
    for number, line in enumerate(lines[1:], start=2):
        # Blank lines, and everything after a #, are not rows
        content = line.split('#', 1)[0]
        if not content.strip():
            continue

        # Refuse a row that is not four fields: a roster path, two function names or -, and a reason
        where = f'{CAPTURE_POINTS}, line {number}'
        fields = [field.strip() for field in content.split('\t')]
        if len(fields) != len(CAPTURE_POINTS_HEADER):
            raise SystemExit(f'{where}: {len(fields)} tab-separated fields, where the header names four')
        example, python_function, matlab_function, why = fields
        if not example.endswith('.py'):
            raise SystemExit(f'{where}: {example} is not a roster path, which ends in .py')
        if python_function != '-' and not python_function.isidentifier():
            raise SystemExit(f'{where}: {python_function} is neither - nor a Python function name')
        if matlab_function != '-' and MATLAB_NAME.fullmatch(matlab_function) is None:
            raise SystemExit(f'{where}: {matlab_function} is neither - nor a MATLAB function name')
        if python_function == '-' and matlab_function == '-':
            raise SystemExit(f'{where}: both functions are -, so the row changes nothing')
        if not why:
            raise SystemExit(f'{where}: the why column is empty, and a capture point must say why')
        if example in points:
            raise SystemExit(f'{where}: {example} already has a row')

        # '-' is the default, which the record holds as None
        points[example] = CapturePoint(
            None if python_function == '-' else python_function,
            None if matlab_function == '-' else matlab_function,
        )
    return points


def capture_bindings() -> dict[str, list[tuple[str, str]]]:
    """Validation/corpus/capture_bindings.tsv, by example: each (name, MATLAB expression) the copy binds, in file order.

    Read whole on every call and never cached, as `capture_points` is and for
    the same reasons. A missing or malformed table stops the run before
    anything is written or judged: a row passed over in silence would leave a
    copy capturing a variable nothing binds, which MATLAB reports only when
    the example has finished computing.
    """
    if not CAPTURE_BINDINGS.exists():
        raise SystemExit(f'{CAPTURE_BINDINGS} does not exist; it is tracked, and `apply` and `verify` read it.')
    lines = CAPTURE_BINDINGS.read_text().splitlines()

    # Refuse any header but the four columns
    if not lines or tuple(lines[0].split('\t')) != CAPTURE_BINDINGS_HEADER:
        raise SystemExit(
            f'{CAPTURE_BINDINGS}: the first line must be the header {" TAB ".join(CAPTURE_BINDINGS_HEADER)}'
        )

    bindings: dict[str, list[tuple[str, str]]] = {}
    for number, line in enumerate(lines[1:], start=2):
        # Blank lines and lines that start with # are not rows; a # further in may belong to the expression
        if not line.strip() or line.lstrip().startswith('#'):
            continue

        # Refuse a row that is not four fields: a roster path, a name, an expression and a reason
        where = f'{CAPTURE_BINDINGS}, line {number}'
        fields = [field.strip() for field in line.split('\t')]
        if len(fields) != len(CAPTURE_BINDINGS_HEADER):
            raise SystemExit(f'{where}: {len(fields)} tab-separated fields, where the header names four')
        example, name, expression, why = fields
        if not example.endswith('.py'):
            raise SystemExit(f'{where}: {example} is not a roster path, which ends in .py')
        names = binding_names(name)
        if names is None:
            raise SystemExit(f'{where}: {name} is not a MATLAB variable name, nor a bracketed list of names and ~')
        if len(set(names)) != len(names):
            raise SystemExit(f'{where}: {name} names an output twice')
        # One expression on one line: a `;` would end it, a `%` would comment out the rest, and `...` continues it
        if not expression or any(mark in expression for mark in (';', '%', '...')):
            raise SystemExit(f'{where}: the expression is empty, or holds a ; a % or a continuation')
        if not why:
            raise SystemExit(f'{where}: the why column is empty, and a binding must say why')
        already = {bound for target, _ in bindings.get(example, []) for bound in binding_names(target) or []}
        if already & set(names):
            raise SystemExit(f'{where}: {example} already binds {", ".join(sorted(already & set(names)))}')
        bindings.setdefault(example, []).append((name, expression))
    return bindings


def binding_names(target: str) -> list[str] | None:
    """The variable names a binding's left-hand side assigns, or None when it is neither form.

    One name, `R`, or a bracketed list of the outputs of one call, `[r1,r2,~]`,
    whose `~` discards an output and names nothing. A list of `~` alone binds
    nothing and is neither form.
    """
    if MATLAB_NAME.fullmatch(target) is not None:
        return [target]
    if BINDING_LIST.fullmatch(target) is None:
        return None
    names = [part.strip() for part in target.strip('[]').split(',') if part.strip() != '~']
    return names or None


def check_bindings(source: str, keys: list[str], bindings: list[tuple[str, str]]) -> None:
    """Raise BindingError unless the copy of this pristine `.m` can carry these bindings beside these keys.

    Every bound name, each name of a bracketed list included, must be the base
    of a key the call captures, or the line would compute something nothing
    reads. And the `.m` must not assign that name anywhere, comments apart: the
    binding would then replace a variable of the example's own, and the key
    would capture the copy's value under a name the `.m` gives another meaning.
    """
    bases = {key_base(key) for key in keys}
    code = '\n'.join(line.split('%', 1)[0] for line in posix_paths(source).splitlines())
    for name in [bound for target, _ in bindings for bound in binding_names(target) or []]:
        if name not in bases:
            raise BindingError(f'capture_bindings.tsv binds {name}, which no declared key in scope captures')
        # An assignment of the name in the code: plain, indexed by () or {}, or as one output of a bracketed list
        plain = re.search(rf'(?<![A-Za-z0-9_.]){re.escape(name)}\s*(?:\([^)=]*\)|\{{[^}}=]*\}})?\s*=(?!=)', code)
        listed = re.search(rf'\[[^\]=]*(?<![A-Za-z0-9_.]){re.escape(name)}(?![A-Za-z0-9_])[^\]=]*\]\s*=(?!=)', code)
        if plain is not None or listed is not None:
            raise BindingError(f'capture_bindings.tsv binds {name}, which the .m already assigns')


def capture_point(example: str) -> CapturePoint:
    """Where this example's capture call goes: its row of capture_points.tsv, or the default on both sides."""
    return capture_points().get(example, CapturePoint(None, None))


def python_function_name(example: str) -> str:
    """The top-level `def` this example's Python call goes in: its capture point's, or the one named after the file."""
    return capture_point(example).python_function or Path(example).stem


def read_batch(path: Path) -> list[str]:
    """The roster paths a batch file names, one per line, with everything after a # ignored."""
    if not path.exists():
        raise SystemExit(f'batch file not found: {path}')
    out = []
    for ln in path.read_text().splitlines():
        ln = ln.split('#', 1)[0].strip()
        if ln:
            out.append(ln)
    return out


def wrap(call: str, indent: str, width: int = 120) -> list[str]:
    """Keep the generated call inside the project's 120-column limit."""
    if len(indent) + len(call) <= width:
        return [indent + call]
    head, args = call.split('(', 1)
    args = args.rstrip(')')
    lines, current = [], indent + head + '('
    pad = ' ' * len(current)
    for i, arg in enumerate([a.strip() for a in args.split(', ')]):
        piece = arg + (', ' if i < len(args.split(', ')) - 1 else '')
        if len(current) + len(piece) > width and current.strip() != head + '(':
            lines.append(current.rstrip())
            current = pad
        current += piece
    lines.append(current + ')')
    return lines


def _scope_names(node: ast.AST, names: set[str]) -> set[str]:
    """Names bound in THIS scope, without descending into nested ones.

    A nested `def`, `lambda` or comprehension is a separate scope in Python, so
    a name bound only inside one does not exist in the enclosing function. The
    `def` itself is bound here and is recorded; its body is not walked.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(child.name)
            continue
        if isinstance(child, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
        elif isinstance(child, ast.alias):
            names.add((child.asname or child.name).split('.')[0])
        elif isinstance(child, ast.ExceptHandler) and child.name:
            names.add(child.name)
        _scope_names(child, names)
    return names


def example_function(tree: ast.Module, example: str) -> ast.FunctionDef | None:
    """The function the Python call goes in: the top-level `def` named after the file, by default.

    THE ONE SPELLING OF THE INSERTION RULE. Three callers need it -- the key
    filter, the Python writer and the report -- and spelled three times they
    would eventually disagree about where the call goes, which is a difference
    nothing on disk records. `example` is the roster path, such as
    `fitting/fumarate_global.py`.

    WHY THE FILE'S STEM, NOT THE LAST TOP-LEVEL `def`. The last `def` is a
    guess about layout that an ordinary edit to the Python example invalidates
    in silence: adding a private plot helper after the example function would
    move the insertion point into the helper, where no declared key is in
    scope, and a Python-side refactor would break the MATLAB side.

    A CAPTURE POINT NAMES ANOTHER TOP-LEVEL `def`, one example at a time. Where
    an example's result exists only inside a helper, the call has to go there:
    top_q_nutation_ensemble_b1_r's driver binds only `nu`, and `offsets` and
    `dnp` are locals of `_top_field_profile_b1_r`. The example's row of
    `Validation/corpus/capture_points.tsv` names the helper, and is read here
    through `python_function_name`; `render_matlab` is handed the same row's
    MATLAB function, so the two sides take their exception from one table.
    """
    # The capture point's function if the table names one, else the one named after the file
    name = python_function_name(example)
    named = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return named[-1] if named else None


def has_capture_call(text: str) -> bool:
    """Does this example already CALL spinach_capture?

    By AST, because the obvious `MARK in text` also matches the IMPORT line
    that instrumentation adds beside the call. The two are always written
    together, so the loose test was right for every file the tool had made --
    and wrong for a file whose call has been taken out to be rewritten: the
    import stays behind, so the loose test still matched, the .py was reported
    "already instrumented" and left alone, and the .m copy was regenerated from
    the new key list anyway. Skipping one side of a two-sided write is worse
    than skipping both -- the two languages then capture different things under
    one manifest, which is a KEY_MISMATCH manufactured by the tooling.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Call) and getattr(n.func, 'id', None) == MARK for n in ast.walk(tree))


def key_parts(key: str) -> tuple[str, list[int | str]]:
    """A key taken apart: its leading name, then each cell index (an int) and each field (a str), in order.

    THE ONE READING OF THE KEY GRAMMAR. A key is a name followed by any number
    of `{k}` -- a cell index, k a positive integer literal, MATLAB's own 1-based
    index -- and `.field`: `answers{2}.obs` is ('answers', [2, 'obs']). The
    base, the generated name and both expressions are derived from this one
    parse, so no two of them can read a key differently. A key outside the
    grammar raises KeyGrammarError naming it, and nothing is rendered from it.

    WHY A KEY CAN NAME A CELL ELEMENT. Some examples keep their results in a
    cell array of differently shaped elements: mn3_trimer_levels.m builds
    `levels=cell(1,3)` with one array of levels per basis, each as tall as its
    basis, and the port a list of three arrays. Neither hook takes such a
    container whole -- spinach_capture.m refuses a value that is not numeric,
    and the Python hook one that numpy cannot make a single numeric array of --
    so each element is captured by a key of its own, `levels{2}`.

    The index stays 1-based in the key because the key is written in MATLAB's
    syntax, as the dotted keys always were, and MATLAB evaluates it verbatim.
    Only `key_expr_python` subtracts one.
    """
    # Refuse a key the grammar does not describe, naming it
    grammar = KEY_GRAMMAR.fullmatch(key)
    if grammar is None:
        raise KeyGrammarError(
            f'key {key} is outside the key grammar: a name, then any number of {{k}}'
            ' (k a positive integer without a leading zero) and .field'
        )

    # The leading name, then every accessor after it, in order
    base = grammar.group('base')
    accessors: list[int | str] = []
    for accessor in KEY_ACCESSOR.finditer(key, len(base)):
        index, field = accessor.groups()
        accessors.append(int(index) if index is not None else field)
    return base, accessors


def key_base(key: str) -> str:
    """The local variable a key is rooted at. `deer_num.deer_trace` -> `deer_num`, `answers{2}.obs` -> `answers`."""
    return key_parts(key)[0]


def key_name(key: str) -> str:
    """What the captured quantity is CALLED, on both sides.

    A field and a cell index each join the name with an underscore --
    `deer_num.deer_trace` becomes `deer_num_deer_trace`, `levels{2}` becomes
    `levels_2` and `answers{2}.obs` becomes `answers_2_obs` -- because the
    comparison joins the two languages by key name and MATLAB cannot take a
    dotted or indexed keyword argument any more than Python can. The index is
    MATLAB's, so the name reads as the key does. The name is derived rather
    than chosen so that the two renderers cannot drift apart on it, and
    `check_keys` refuses two keys of one example that derive the same name.
    """
    base, accessors = key_parts(key)
    return base + ''.join(f'_{accessor}' for accessor in accessors)


def key_expr_python(key: str) -> str:
    """The Python expression for a key: a field is a dict subscript, a cell index a 0-based list index.

    `answers{2}.obs` -> `answers[1]['obs']`. A MATLAB cell array is a list in
    the port, as `levels` is in mn3_trimer_levels.py, so the index is the one
    part of a key whose value, and not only its spelling, differs between the
    two expressions.
    """
    base, accessors = key_parts(key)
    expression = base
    for accessor in accessors:
        expression += f'[{accessor - 1}]' if isinstance(accessor, int) else f"['{accessor}']"
    return expression


def key_expr_matlab(key: str) -> str:
    """The MATLAB expression for a key: the key itself, since `{k}` and `.field` are MATLAB's own syntax."""
    return key


def check_keys(keys: list[str]) -> None:
    """Refuse a key list `apply` cannot render: a key outside the grammar, or two keys with one generated name.

    Two keys that generate one name -- `a{1}` beside `a_1`, or one key written
    twice -- would put two quantities under one name, which the comparison,
    joining the two languages by name, cannot tell apart; Python refuses a
    repeated keyword argument outright. They are refused rather than renamed,
    because any renaming would be a choice the manifest did not make.
    """
    # The key each generated name came from, so that a collision names both keys
    named: dict[str, str] = {}
    for key in keys:
        name = key_name(key)
        if name in named:
            raise KeyGrammarError(f'keys {named[name]} and {key} both generate the name {name}')
        named[name] = key


def keys_in_scope(example: str, keys: list[str]) -> tuple[list[str], list[str]]:
    """Split `keys` into those visible where the call goes, and those that are not.

    WHY THIS EXISTS. The capture call is inserted at the end of the function
    `example_function` names -- the example's own, unless its capture point
    names a helper -- but the manifest derives its keys from what the example
    DISPLAYS, and a fitting example displays a spectrum computed inside the
    optimiser's cost function. `spec_theo_h` is a local of that nested `errfun`
    and does not exist at the outer scope at all.

    That is not a capture that silently does nothing -- Python evaluates
    argument expressions AT THE CALL SITE, before `spinach_capture` is entered,
    so a name that is out of scope raises NameError and takes the example down
    EVEN WITH CAPTURE SWITCHED OFF.

    MATLAB shares the filtered list rather than being analysed separately. It
    would fail the same way -- "Unrecognized function or variable" out of a
    local function's workspace -- with no static check to catch it, and the
    comparison joins by key, so a key only one side can capture is worthless.
    """
    path = EXAMPLES / example
    tree = ast.parse(path.read_text())
    fn = example_function(tree, example)
    if fn is None:
        return [], list(keys)

    visible = _scope_names(tree, set())
    args = fn.args
    visible |= {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    for extra in (args.vararg, args.kwarg):
        if extra is not None:
            visible.add(extra.arg)
    visible |= _scope_names(fn, set())

    # The BASE of a key is what has to be in scope: `deer_num.deer_trace` is
    # visible exactly when `deer_num` is, `answers{2}.obs` when `answers` is,
    # and the element and the field are resolved at run time by whichever
    # language is evaluating them.
    kept = [k for k in keys if key_base(k) in visible]
    dropped = [k for k in keys if key_base(k) not in visible]
    return kept, dropped


def keys_for(example: str, row: dict[str, str]) -> tuple[list[str], list[str]]:
    """The keys `apply` would instrument this example with, and the ones it drops.

    Factored out for the same reason `render_matlab` is: `verify` has to arrive
    at the key list by exactly the path `apply` took, or a copy that is perfectly
    in step reads as drift. The manifest's `-` is its spelling of "no keys" and
    is not a key name.

    A declared key `check_keys` refuses raises KeyGrammarError here, before any
    scope is read, so `apply` books the row FAIL and `verify` the copy
    unmanifested, and neither side is rendered from it.
    """
    declared = [k for k in row['keys'].split(',') if k and k != '-']
    # Refuse the whole list if any one of its keys cannot be rendered
    check_keys(declared)
    return keys_in_scope(example, declared)


def instrument_python(example: str, keys: list[str], dry: bool) -> str:
    """Insert the capture call at the end of the body of the function `example_function` names.

    A FUNCTION THAT ENDS IN A `return` OR A `raise` IS REFUSED. The call goes
    after the function's last statement, so it would sit after that one and
    never run, and nothing would say so: `has_capture_call` finds the dead call
    and books the example instrumented ever after, the Python side writes no
    capture, and the parity row reads MISSING(python). A capture point makes
    the shape likely, because a helper commonly ends by handing back its
    result: xix_q_con_time_ensemble_r_T1e's `_xix_contact_curve_ensemble_r`
    ends `return contact_times, dnp`, and its row keeps the Python default, but
    a row naming that helper would have put the call after the `return`. Only
    the last statement is read: a final `if`, `with` or `try` every path of
    which returns is not caught.
    """
    path = EXAMPLES / example
    text = path.read_text()
    if has_capture_call(text):
        return 'skip: already instrumented'

    tree = ast.parse(text)
    fn = example_function(tree, example)
    if fn is None:
        return f'FAIL: no top-level def named {python_function_name(example)}'

    # Refuse a function whose last statement is a return or a raise, after which the call would never run
    last = fn.body[-1]
    if isinstance(last, (ast.Return, ast.Raise)):
        ending = 'return' if isinstance(last, ast.Return) else 'raise'
        return f'FAIL: {fn.name}() ends in a `{ending}` on line {last.lineno}, so a call after it would never run'

    lines = text.splitlines()
    # end_lineno is 1-based and inclusive; the body ends there.
    end = fn.end_lineno
    body_indent = ' ' * (fn.body[0].col_offset)

    call = f'{MARK}(' + ', '.join(f'{key_name(k)}={key_expr_python(k)}' for k in keys) + ')'
    block = [''] + wrap(call, body_indent)

    new_lines = lines[:end] + block + lines[end:]
    new_text = '\n'.join(new_lines) + '\n'

    # The import. Examples import from the flat namespace, which is the house
    # style; a file that imports nothing from spintropy gets its own line.
    new_text = add_python_import(new_text)

    # Never write a file that does not parse: a malformed edit multiplied over the corpus is a wrecked tree
    try:
        ast.parse(new_text)
    except SyntaxError as err:
        return f'FAIL: edit would not parse ({err.msg} at line {err.lineno})'

    if not dry:
        path.write_text(new_text)
    return f'ok: {len(keys)} key(s)'


def add_python_import(text: str) -> str:
    """Add spinach_capture to the example's `from spintropy import ...`.

    Located by AST, not by regex. Many examples write the import in the
    parenthesised multi-line form:

        from spintropy import (
            create,
            basis,
        )

    and a `^from spintropy import (.+)$` pattern matches only its first line,
    capturing "(" as the name list. The node's lineno and end_lineno give the
    true span in both forms.
    """
    tree = ast.parse(text)
    node = None
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == 'spintropy' and n.level == 0:
            node = n
            break

    lines = text.splitlines()

    if node is not None:
        names = sorted({a.name for a in node.names} | {MARK})
        if MARK in {a.name for a in node.names}:
            return text
        single = f'from spintropy import {", ".join(names)}'
        if len(single) <= 120:
            replacement = [single]
        else:
            replacement = ['from spintropy import ('] + [f'    {n},' for n in names] + [')']
        # lineno is 1-based inclusive, end_lineno likewise.
        new_lines = lines[: node.lineno - 1] + replacement + lines[node.end_lineno :]
        return '\n'.join(new_lines) + '\n'

    # No spintropy import at all -- put one after the last top-level import.
    last = None
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            last = n
    if last is None:
        return text
    new_lines = lines[: last.end_lineno] + [f'from spintropy import {MARK}'] + lines[last.end_lineno :]
    return '\n'.join(new_lines) + '\n'


def posix_paths(text: str) -> str:
    """Rewrite Windows-style relative path literals to POSIX separators.

    Some examples in the pristine tree open a data file through a literal
    written on Windows -- `karplus_fit('.\\leu_chi_data',...)`. MATLAB on
    Linux does not translate the backslash: it is an ordinary filename
    character, so `dir()` and `gparse()` match nothing. The failure is
    SILENT wherever the caller tolerates an empty result -- karplus_fit
    then least-squares-solves a 0x3 system and returns A=B=C=0 with NaN
    error bars.

    Anchored on a quoted literal that BEGINS `.\\` or `..\\`, because a
    backslash is otherwise common and legitimate in MATLAB strings: plot
    labels are full of TeX (`'\\tau = '`, `'\\langle I_Z \\rangle'`) and
    rewriting those would corrupt every figure in the corpus.
    """
    return re.sub(r"('\.{1,2})((?:\\[^'\\\n]+)+')", lambda m: m.group(1) + m.group(2).replace('\\', '/'), text)


def render_matlab(
    source: str,
    keys: list[str],
    matlab_function: str | None = None,
    bindings: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
) -> str:
    """The instrumented copy's exact text, as a pure function of its four inputs.

    `bindings` are the example's rows of capture_bindings.tsv, as (name,
    expression) pairs: each becomes one line, `name=expression;`, in a block
    of its own just above the capture block, so that the call can capture a
    result the `.m` never names. With none, the copy has the capture block
    alone.

    THIS IS THE ONE DEFINITION OF THE RENDERING, and it is separate from the
    writing below for the sake of `verify`, which re-renders a tracked copy in
    memory and compares bytes. Written twice, the two spellings of the
    insertion rule would eventually disagree, and every finding would then be a
    question about which of them is right rather than a fact about the copy.

    WHERE THE CALL GOES. Before the last line that is `end` alone within the
    span of the file's first column-0 `function` -- the function MATLAB runs,
    and the one named after the file in every copy -- or, when
    `matlab_function` names one, within the span of the column-0 `function`
    that declares that name (the example's capture point; see
    `example_function`). A span runs from its `function` line to the next
    column-0 `function` line or the end of the file. `matlab_insertion_index`
    finds the line, and raises InsertionPointError for a file that has none, so
    nothing is rendered from it.

    WHY NOT THE FILE'S LAST `end`. That line closes the file's LAST function,
    so in a file with a local function the call would go into the local
    function, a workspace of its own, where the declared keys need not exist:
    a fitting example captures `answer`, which its local `errfun` never names.
    A file with one function renders the same either way.
    """
    text = posix_paths(source)
    args = ', '.join(f"'{key_name(k)}',{key_expr_matlab(k)}" for k in keys)
    call = f'{MARK}({args});'

    lines = text.splitlines()
    # The line the block goes before: the closing `end` of the capture function
    insert_at = matlab_insertion_index(lines, matlab_function)

    # The binding block, when there are bindings, then the capture block, each after a blank line
    block = []
    if bindings:
        block += ['', *BINDING_HEADER]
        block += [f'{name}={expression};' for name, expression in bindings]
    block += ['', *BLOCK_HEADER]
    block += wrap_matlab(call)
    block += ['']

    new_lines = lines[:insert_at] + block + lines[insert_at:]
    return '\n'.join(new_lines) + '\n'


def matlab_insertion_index(lines: list[str], matlab_function: str | None) -> int:
    """The index of the line the capture block goes before: the closing `end` of the capture function.

    The capture function is the file's first column-0 `function`, or the one
    that declares `matlab_function` when that is given; `render_matlab` says
    why. A file with no column-0 `function`, with no single one declaring that
    name, or whose function's span has no line that is `end` alone raises
    InsertionPointError naming what is missing.
    """
    # Every column-0 function line, each of which starts a span
    starts = [index for index, line in enumerate(lines) if FUNCTION_LINE.match(line)]
    if not starts:
        raise InsertionPointError('the .m has no column-0 function line')

    # The capture function's line: the first, or the one line declaring the name asked for
    if matlab_function is None:
        start = starts[0]
    else:
        named = []
        for index in starts:
            declared = FUNCTION_NAME.match(lines[index])
            if declared is not None and declared.group(1) == matlab_function:
                named.append(index)
        if len(named) != 1:
            raise InsertionPointError(f'the .m declares {len(named)} column-0 functions named {matlab_function}')
        start = named[0]

    # The last line that is `end` alone before the next column-0 function, searched from the bottom
    later = [index for index in starts if index > start]
    stop = later[0] if later else len(lines)
    for index in range(stop - 1, start, -1):
        if END_LINE.match(lines[index]):
            return index
    raise InsertionPointError(f'no line that is `end` alone closes the function on line {start + 1} of the .m')


def split_block(text: str) -> tuple[list[str] | None, list[str] | None]:
    """Take a rendered copy apart again: (the source lines, the call lines).

    The inverse of `render_matlab`'s insertion, and only of that -- it returns
    `(None, None)` for anything whose block is missing or misshapen rather than
    guessing where the boundary was. `verify` uses it to say WHICH of the two
    inputs moved, which matters because the repairs differ: a changed key list
    is repaired by re-running `apply`, a changed pristine `.m` needs the corpus
    re-run behind it, and a hand-edit needs a human.
    """
    lines = text.splitlines()
    if BLOCK_HEADER[0] not in lines:
        return None, None
    i = lines.index(BLOCK_HEADER[0])
    if i == 0 or lines[i - 1] != '' or lines[i : i + len(BLOCK_HEADER)] != list(BLOCK_HEADER):
        return None, None
    j = i + len(BLOCK_HEADER)
    while j < len(lines) and lines[j] != '':
        j += 1
    if j == len(lines):
        return None, None
    # The binding block, when the copy has one, sits just above and is no source line either
    head = lines[: i - 1]
    bound = binding_lines(text)
    if bound is not None:
        head = head[: len(head) - len(bound) - len(BINDING_HEADER) - 1]
    return head + lines[j + 1 :], lines[i + len(BLOCK_HEADER) : j]


def binding_lines(text: str) -> list[str] | None:
    """The lines a rendered copy binds results with, or None when it has no binding block in the shape written.

    The block is a blank line, BINDING_HEADER and the binding lines, and it
    ends where the capture block's own blank line begins.
    """
    lines = text.splitlines()
    if BINDING_HEADER[0] not in lines or BLOCK_HEADER[0] not in lines:
        return None
    # Both headers' lines, and None for a binding block of any shape but the one written
    k = lines.index(BINDING_HEADER[0])
    i = lines.index(BLOCK_HEADER[0])
    start = k + len(BINDING_HEADER)
    if k == 0 or lines[k - 1] != '' or lines[k:start] != list(BINDING_HEADER) or i - 1 <= start:
        return None
    if lines[i - 1] != '' or '' in lines[start : i - 1]:
        return None
    return lines[start : i - 1]


def block_index(text: str) -> int | None:
    """How many source lines precede the capture block in a rendered copy, or None when it has no block.

    The position half of `split_block`'s inverse: a copy whose source and call
    both match can still differ in where the call sits, which is the drift a
    change of insertion rule or of capture point leaves behind.
    """
    lines = text.splitlines()
    if BLOCK_HEADER[0] not in lines:
        return None
    # A binding block sits between the source and the capture block, and is counted with neither
    bound = binding_lines(text)
    generated_above = 0 if bound is None else len(bound) + len(BINDING_HEADER) + 1
    return lines.index(BLOCK_HEADER[0]) - 1 - generated_above


def instrument_matlab(
    counterpart: str | None,
    keys: list[str],
    dry: bool,
    matlab_function: str | None = None,
    bindings: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
) -> str:
    """Write the instrumented copy under Validation/matlab-examples/.

    `counterpart` is the roster's SECOND column, so the copy mirrors
    `Spinach-main-live/` rather than the Python tree -- that is the layout a
    capturing run resolves against, since `stage` lays each copy over the
    pristine `.m` of the same relative path. The two columns name different
    paths wherever the Python tree and the reference tree follow different
    layouts, and an upstream move that the port does not follow parts them, so
    the second column stays the key.

    `matlab_function` is the example's MATLAB capture point, None for the
    default (see `render_matlab`). The copy is rendered on a dry run as well,
    so that `plan` books a copy with no insertion point FAIL exactly as `apply`
    does, before anything is written.
    """
    if counterpart is None:
        return 'FAIL: not in the roster'
    rel_m = counterpart[: -len('.py')] + '.m'
    src = REFERENCE / rel_m
    dst = GENERATED / rel_m
    if not src.exists():
        return 'FAIL: no .m counterpart'

    # Render first, on a dry run too, so that a copy with no insertion point is a FAIL and not a write
    try:
        source = src.read_text(errors='replace')
        check_bindings(source, keys, list(bindings))
        text = render_matlab(source, keys, matlab_function, bindings)
    except (InsertionPointError, BindingError) as err:
        return f'FAIL: {err}'
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    return f'ok: {len(keys)} key(s)'


def wrap_matlab(call: str, width: int = 100) -> list[str]:
    """MATLAB continuation is `...`, and the call must stay readable."""
    if len(call) <= width:
        return [call]
    head, args = call.split('(', 1)
    args = args.rstrip(');')
    parts = [p.strip() for p in re.findall(r"'[^']*',[^,]+", args)]
    lines, current = [], head + '('
    pad = ' ' * len(current)
    for i, part in enumerate(parts):
        piece = part + (',' if i < len(parts) - 1 else '')
        if len(current) + len(piece) > width and current != head + '(':
            lines.append(current + ' ...')
            current = pad
        current += piece
    lines.append(current + ');')
    return lines


def run(batch_path: Path, dry: bool) -> int:
    """Instrument a batch on both sides. Returns the exit code.

    NON-ZERO WHEN A COPY THE BATCH ASKED FOR COULD NOT BE WRITTEN. The summary
    keeps two opposite facts apart: the manifest declining to instrument a row
    (`untouched`), and a row it asked for that could not be instrumented
    (BLOCKED or failed), so that missing copies never read as "nothing needed
    doing".

    BOTH SIDES OR NEITHER. A row's two sides are judged on a dry run before
    either is written, and a FAIL on either side writes neither. Writing one
    side alone would leave one language capturing under a manifest row the
    other never runs. A failed row prints both sides' verdicts from the dry run, where a side
    that would have been written still reads `ok`, and says that neither side
    would be written (`plan`) or was (`apply`).
    """
    rows = manifest()
    examples = read_batch(batch_path)
    counterparts = m_paths()

    counts = {'py': 0, 'ml': 0, 'skip': 0, 'BLOCKED': 0, 'FAIL': 0, 'dropped': 0}
    for example in examples:
        row = rows.get(example)
        if row is None:
            print(f'  FAIL  {example}: not in the manifest')
            counts['FAIL'] += 1
            continue
        if row['status'] != 'OK':
            print(f'  skip  {example}: status {row["status"]}')
            counts['skip'] += 1
            continue

        # Only what is in scope where the call lands -- see keys_in_scope. A
        # declared key that cannot be rendered fails the row before either side
        # is touched.
        try:
            keys, dropped = keys_for(example, row)
        except KeyGrammarError as err:
            print(f'  FAIL  {example}: {err}')
            counts['FAIL'] += 1
            continue
        if dropped:
            counts['dropped'] += len(dropped)
            print(f'  keys  {example}: out of scope at the capture point, not captured: {", ".join(dropped)}')
        if not keys:
            # Better uninstrumented than instrumented with nothing sayable: a
            # capture call with no keys claims an agreement it never tested. But
            # this is BLOCKED and not `skip` -- the manifest asked for this copy
            # and it cannot be written, where a `skip` is the manifest declining
            # to ask. The insertion point is named because it is the usual cause.
            print(f'  BLOCKED  {example}: no declared key is in scope in {insertion_point(example)}')
            counts['BLOCKED'] += 1
            continue

        # Both sides judged dry first, then written only if neither failed
        matlab_function = capture_point(example).matlab_function
        bindings = capture_bindings().get(example, [])
        py = instrument_python(example, keys, dry=True)
        ml = instrument_matlab(counterparts.get(example), keys, True, matlab_function, bindings)
        failed = 'FAIL' in py or 'FAIL' in ml
        if not dry and not failed:
            py = instrument_python(example, keys, dry=False)
            ml = instrument_matlab(counterparts.get(example), keys, False, matlab_function, bindings)
        # Counted per side: the Python example is edited once and skipped ever after, while the
        # MATLAB copy is rebuilt from the pristine .m every time, so one number for both cannot say
        # which happened
        if failed:
            counts['FAIL'] += 1
            verdict = 'FAIL'
        else:
            wrote_py = not py.startswith('skip')
            wrote_ml = not ml.startswith('skip')
            counts['py'] += wrote_py
            counts['ml'] += wrote_ml
            verdict = 'ok' if (wrote_py or wrote_ml) else 'skip'
            counts['skip'] += verdict == 'skip'
        if verdict != 'ok' or dry:
            print(f'  {verdict:4}  {example}\n          py: {py}\n          ml: {ml}')
            # On a failed row both verdicts are the dry run's, and neither side is acted on
            if failed:
                print(f'          neither side {"would be" if dry else "was"} written')

    action = 'WOULD WRITE' if dry else 'WROTE'
    print(
        f'\n{action}: {counts["py"]} python example(s), {counts["ml"]} matlab copy(ies)'
        f', {counts["skip"]} untouched, {counts["BLOCKED"]} BLOCKED, {counts["FAIL"]} failed'
        f', {counts["dropped"]} key(s) dropped as out of scope'
    )
    if dry:
        print('Re-run with `apply` to write.')
    # A dry run gates too: `plan` says whether the batch can be applied, and a batch
    # carrying a copy that cannot be written cannot, which a line of prose alone would hide
    return 1 if (counts['BLOCKED'] or counts['FAIL']) else 0


def stage(destination: Path, overlay: bool) -> None:
    """Build a run's TEMPLATE at `destination`: Spinach's layout, its examples tree copied.

    `destination/examples` is a COPY of Spinach-main-live/examples. When
    `overlay` is set, every instrumented copy under Validation/matlab-examples/
    is laid over its pristine counterpart; `--pristine` clears it, for a run
    that captures nothing. Every other top-level entry of Spinach-main-live/,
    except scratch/ and the dot-entries, is a link to the mirror's own, so a
    future `../../interfaces` would resolve as today's `../../etc` does.
    Nothing runs from the template itself: `workdir` builds each example a
    working root from it. The sweep, scripts/oneoff_sweep.py, stages one
    template for each run, under tmp/oneoff/, and each of its jobs builds its
    example's working root in the job's own scratch
    (scripts/submit/slurm/oneoff.sbatch). Removing a template or a working root
    is its caller's to do: stage() and workdir() delete nothing.

    WHY THE COPIES ARE STAGED AT ALL. They are tracked under
    Validation/matlab-examples/, where they are source and reviewable in a
    diff, but they cannot run from there: examples name files by quoted paths
    relative to their own folder, beginning ./ or ../ -- or, written on
    Windows, .\\ as karplus_curves/tyr_chi_fit's '.\\tyr_chi_data' does, which
    its copy spells './tyr_chi_data' (posix_paths) -- and those files are not
    beside the copies. nmr_liquids/noesy_methanol's
    gparse('../standard_systems/methanol.log'), for one, finds nothing beside
    its copy.

    WHY A TEMPLATE OF THE RUN'S OWN. One fixed tree, cleared at every call,
    would let a second capturing run delete the tree a first one is still
    executing from. So the caller names the destination (the sweep names one
    for each run, by the run's name and its start time), and a destination that is not empty is
    refused rather than cleared or updated: stage() deletes nothing, and every
    run builds its template afresh, so no run executes an older run's
    instrumentation.

    WHY SPINACH'S LAYOUT. MATLAB's run() changes into the example's own folder,
    and examples reach data by paths relative to it. Some climb out of
    examples/ altogether -- imaging examples to ../../etc/phantoms/ and
    fundamentals/quadratures examples to ../../../kernel/grids/ -- and
    nmr_solids examples reach ../../examples/standard_systems/glycine.log. Here
    examples/ sits beside etc/ and kernel/ as it does in the mirror, so all of
    them resolve, and no `examples` link is needed beside the tree.

    WHY examples/ IS A COPY AND NOT LINKS. run() executes in the example's own
    folder, and examples save into it over files upstream tracks: by save() --
    the OC-MQMAS optimisations, the kernel_estimation examples and
    tm_1igv_distr_fit -- and by savefig(), under dnp_sol/steady_state/. Through
    links such a write would land in the mirror. A copy shares no file with the
    mirror.

    WHY scratch/ IS NOT LINKED. It holds no reference data -- git ignores all
    of it but its .gitignore and readme.txt -- and no example names it. It is
    where create.m makes each job's spinach_job_<id> directory when sys.scratch
    is unset, as no example sets it, under the root it takes from
    which('existentials'), which is the mirror's on MATLAB's path whatever
    folder an example runs from. A link would only give an example a path into
    a directory of the mirror that runs write into.

    A LINK UNDER THE MIRROR'S examples/ IS REFUSED. The copy would carry it into
    the template, workdir() into a working root, and an example's save through
    it, or an overlay onto it, would land at its target, which may be in the
    mirror. The refusal turns an upstream change that adds one into a stop
    rather than a write into the reference.
    """
    # Refuse a destination that is a link, is not a directory, or holds anything
    if destination.is_symlink():
        raise SystemExit(f'refusing to stage into {destination}: it is a symbolic link')
    if destination.exists() and not destination.is_dir():
        raise SystemExit(f'refusing to stage into {destination}: it is not a directory')
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit(f'refusing to stage into {destination}: it is not empty, and stage() deletes nothing')
    if overlay and not GENERATED.exists():
        raise SystemExit(f'{GENERATED.relative_to(ROOT)} does not exist -- nothing to stage.')

    # Refuse a mirror whose examples/ holds a link, which the copy would carry, and a write through it reach
    links = sorted(
        os.path.relpath(os.path.join(folder, name), REFERENCE)
        for folder, directories, files in os.walk(REFERENCE)
        for name in [*directories, *files]
        if os.path.islink(os.path.join(folder, name))
    )
    if links:
        shown = ', '.join(links[:3]) + (f', and {len(links) - 3} more' if len(links) > 3 else '')
        raise SystemExit(
            f'refusing to stage {REFERENCE}: it holds {len(links)} link(s), {shown}; a copy would carry them,'
            ' and a write through one would land at its target'
        )

    # Copy the pristine examples tree whole, so that no file under it is the mirror's
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REFERENCE, destination / 'examples', symlinks=True)
    copied = sum(len(names) for _, _, names in os.walk(destination / 'examples'))

    # Lay each instrumented copy over its pristine counterpart
    copies = sorted(GENERATED.rglob('*.m')) if overlay else []
    for copy in copies:
        target = destination / 'examples' / copy.relative_to(GENERATED)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(copy, target)

    # Link every other top-level entry of the mirror, except scratch/ and the dot-entries
    linked = 0
    for entry in sorted(LIVE.iterdir()):
        if entry.name in ('examples', 'scratch') or entry.name.startswith('.'):
            continue
        (destination / entry.name).symlink_to(entry.resolve())
        linked += 1

    print(
        f'staged {destination}: {copied} files of Spinach-main-live/examples copied, {len(copies)} instrumented'
        f' copies laid over them, {linked} entries of Spinach-main-live linked beside them'
    )


def workdir(template: Path, rel_m: str, destination: Path) -> None:
    """Build ONE example's WORKING ROOT at `destination`, from a run's template.

    `rel_m` is the example's .m relative to examples/, such as
    `imaging/phase_encoding_2d.m`. The root has the template's layout. Its
    top-level entries link to the same mirror targets as the template's, never
    to the template's links. Its examples/ is built down the example's folder:
    each level above that folder is a real directory whose other entries link
    into the template, and the folder itself is a real directory holding a COPY
    of every regular file of the template's folder, with each subdirectory
    linked. Each MATLAB job of the sweep builds one for its example, in the
    job's own scratch, and runs the example from it
    (scripts/submit/slurm/oneoff.sbatch). A destination that is not empty is
    refused rather than cleared: workdir() deletes nothing.

    WHY A ROOT FOR EACH EXAMPLE, AND NOT ONE TREE FOR THE RUN. Examples read
    what their siblings save into the same folder: tm_1igv_lcurve.m loads the
    tm_1igv_chi_eff.mat that tm_1igv_distr_fit.m saves, kernel_application.m
    the hiper_kernel_antenna.mat of kernel_from_antenna.m, and
    mqmas_efficiency.m the mq_exc_5q.mat, mq_conv_5q.mat and ct_pulse.mat of
    mq_excitation, mq_conversion and ct_selective. In one tree for the run, a
    consumer's input would depend on whether its producer happened to run
    first, whenever one run holds both. From a root of its own, an example
    reads its folder as the mirror ships it.

    WHY ONLY THE EXAMPLE'S OWN FOLDER IS COPIED. It is where run() executes,
    and where every example that writes a file writes it: each save() and
    savefig() target in the mirror's examples is a bare file name, and no
    example calls saveas, print, exportgraphics, diary, mkdir, movefile,
    copyfile or fopen for writing. The rest of examples/ is linked into the
    run's template rather than into the mirror, so a write there would land in
    the template, never in the mirror.
    """
    # Refuse an example path that is absolute, names no .m, or has a component that is not a plain name
    parts = rel_m.split('/')
    if rel_m.startswith('/'):
        raise SystemExit(
            f'refusing to build a working root for {rel_m}: the path is absolute, not relative to examples/'
        )
    if not rel_m.endswith('.m'):
        raise SystemExit(f'refusing to build a working root for {rel_m}: it does not end in .m')
    if any(part in ('', '.', '..') for part in parts):
        raise SystemExit(f"refusing to build a working root for {rel_m}: it has an empty, '.' or '..' component")

    # Refuse a template that stage() did not build, or that does not hold the example
    examples = template.resolve() / 'examples'
    if examples.is_symlink() or not examples.is_dir():
        raise SystemExit(f'refusing to build a working root from {template}: its examples/ is not a real directory')
    if (examples / rel_m).is_symlink() or not (examples / rel_m).is_file():
        raise SystemExit(f'refusing to build a working root for {rel_m}: {examples / rel_m} is not a regular file')

    # Refuse a destination that is a link, is not a directory, or holds anything
    if destination.is_symlink():
        raise SystemExit(f'refusing to build a working root at {destination}: it is a symbolic link')
    if destination.exists() and not destination.is_dir():
        raise SystemExit(f'refusing to build a working root at {destination}: it is not a directory')
    if destination.exists() and any(destination.iterdir()):
        raise SystemExit(
            f'refusing to build a working root at {destination}: it is not empty, and workdir() deletes nothing'
        )

    # Link each top-level entry to the mirror target the template's link names, never to the link itself
    destination.mkdir(parents=True, exist_ok=True)
    linked = 0
    for entry in sorted(template.iterdir()):
        if entry.name == 'examples':
            continue
        (destination / entry.name).symlink_to(os.readlink(entry))
        linked += 1

    # Walk down to the example's folder, linking every entry of each level but the next one on the path
    folder = parts[:-1]
    source_dir, target_dir = examples, destination / 'examples'
    for name in folder:
        target_dir.mkdir()
        for entry in sorted(source_dir.iterdir()):
            if entry.name != name:
                (target_dir / entry.name).symlink_to(entry)
                linked += 1
        source_dir, target_dir = source_dir / name, target_dir / name

    # In the example's own folder, copy every regular file and link everything else
    target_dir.mkdir()
    copied = 0
    for entry in sorted(source_dir.iterdir()):
        if entry.is_symlink():
            (target_dir / entry.name).symlink_to(os.readlink(entry))
            linked += 1
        elif entry.is_file():
            shutil.copy2(entry, target_dir / entry.name)
            copied += 1
        else:
            (target_dir / entry.name).symlink_to(entry)
            linked += 1

    # Report the example's folder by its path under the root
    own_folder = '/'.join(['examples', *folder])
    print(f'working root {destination}: {copied} files of {own_folder} copied, {linked} entries linked')


def status() -> None:
    """Print how many examples are instrumentable and how many on each side carry a capture call."""
    rows = manifest()
    done_py = [e for e in rows if (EXAMPLES / e).exists() and has_capture_call((EXAMPLES / e).read_text())]
    done_ml = list(GENERATED.rglob('*.m'))
    ok = [e for e, r in rows.items() if r['status'] == 'OK']
    print(f'  {len(ok):5d}  instrumentable (status OK)')
    print(f'  {len(done_py):5d}  Python examples carry a capture call')
    print(f'  {len(done_ml):5d}  MATLAB copies generated')
    print(f'  {len(ok) - len(done_py):5d}  remaining')


def _baseline_sha() -> str | None:
    """The upstream SHA the last inventory ran FROM, or None if it is unrecorded."""
    if not BASELINE.exists():
        return None
    for line in BASELINE.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line:
            return line
    return None


def _git(*args: str) -> subprocess.CompletedProcess[bytes] | None:
    """Run git inside the reference tree, or None if git cannot be run at all."""
    try:
        return subprocess.run(['git', '-C', str(LIVE), *args], capture_output=True, check=False)
    except OSError:
        return None


class Generation(NamedTuple):
    """One upstream commit whose `examples/<rel>` is exactly some copy's source text.

    The FULL sha is carried, not the abbreviation the report prints. The
    abbreviation is for a reader; `git merge-base` is asked about a commit, and
    a 7-character prefix set against a 40-character baseline is no relationship.
    """

    sha: str
    date: str
    subject: str

    def describe(self) -> str:
        """The commit as the report prints it: abbreviated sha, date and subject."""
        return f'{self.sha[:7]} ({self.date}) {self.subject[:56]}'


def upstream_generation(rel: str, source: list[str]) -> Generation | None:
    """Which upstream commit's `examples/<rel>` is EXACTLY this copy's source text.

    WHY GO TO GIT AT ALL. A copy whose source text no longer matches the
    pristine `.m` has two histories with two different repairs -- upstream
    edited the `.m`, or somebody hand-edited the copy -- and the bytes on disk
    cannot tell them apart. Upstream's own history can, exactly: if the copy's
    source text IS a past generation of that file, the copy is untouched and
    upstream moved underneath it. `Spinach-main-live/` is its own repository --
    it carries a `.git`, and the parent repo tracks none of its files -- so this
    reads that repository.

    IT WALKS THE HISTORY RATHER THAN CHECKING THE BASELINE ALONE. A drifted
    copy's source can match neither the current `.m` nor the SHA in
    `Validation/upstream_baseline.txt`, but an earlier upstream commit, and a
    check of the baseline alone would answer "not separated" for every such
    copy.

    Bounded at HISTORY_CAP commits and run ONLY for copies already known to
    differ, so the cost is a handful of `git show` calls on a handful of files.
    Past the bound it returns None and the caller says so. A commit at which the
    path did not exist -- before a rename `--follow` crossed -- simply does not
    resolve and is skipped.
    """
    log = _git(
        'log', f'--max-count={HISTORY_CAP}', '--follow', '--format=%H %ad %s', '--date=short', '--', f'examples/{rel}'
    )
    if log is None or log.returncode != 0:
        return None
    for line in log.stdout.decode(errors='replace').splitlines():
        sha, _, rest = line.partition(' ')
        date, _, subject = rest.partition(' ')
        blob = _git('show', f'{sha}:examples/{rel}')
        if blob is None or blob.returncode != 0:
            continue
        if posix_paths(blob.stdout.decode(errors='replace')).splitlines() == source:
            return Generation(sha, date, subject)
    return None


def _is_ancestor(older: str, newer: str) -> bool | None:
    """Does `older` reach `newer` through upstream's history? None if git cannot say.

    `git merge-base --is-ancestor` exits 0 for yes and 1 for no, and ANYTHING
    ELSE IS AN ERROR RATHER THAN A NO -- 128 for a revision the repository does
    not have. Folding that third outcome into "no" would state a relation the
    check never established.
    """
    proc = _git('merge-base', '--is-ancestor', older, newer)
    if proc is None or proc.returncode not in (0, 1):
        return None
    return proc.returncode == 0


def _baseline_relation(sha: str) -> str:
    """Where `sha` sits relative to `Validation/upstream_baseline.txt`, MEASURED.

    Six states, and the wording names which one holds rather than implying it.
    Ancestry is asked BOTH WAYS because one question cannot separate the three
    interesting answers: `sha` reaching the baseline and the baseline reaching
    `sha` are both true only for the same commit, exactly one is true for an
    ancestor or a descendant, and neither is true for two commits on diverged
    branches. "No baseline recorded" is answered without asking git at all.

    THE THREE-WAY ANSWER IS NOT COSMETIC. `upstream_generation` walks
    `git log --follow` from HEAD, so a match is guaranteed to be an ancestor of
    HEAD and of nothing else: a copy regenerated after the last sync and then
    overtaken by a further upstream edit is a DESCENDANT of the baseline, and
    reading OLDER there points the repair at the wrong end of the history.
    """
    baseline = _baseline_sha()
    if baseline is None:
        return f'NO baseline is recorded in {BASELINE.name}, so nothing is claimed about one'
    short = baseline[:7]
    forward = _is_ancestor(sha, baseline)
    backward = _is_ancestor(baseline, sha)
    if forward is None or backward is None:
        return f'its relation to the recorded baseline {short} is UNMEASURED (git could not answer)'
    if forward and backward:
        return f'which IS the recorded baseline {short}'
    if forward:
        return f'an ANCESTOR of the recorded baseline {short}'
    if backward:
        return f'a DESCENDANT of the recorded baseline {short} (newer than the last inventory ran from)'
    return f'NEITHER an ancestor nor a descendant of the recorded baseline {short}'


def _source_reason(rel: str, source: list[str]) -> str:
    """Why a copy's source no longer matches the pristine .m: the upstream generation it came from, or NOT SEPARATED."""
    generation = upstream_generation(rel, source)
    if generation is None:
        return (
            'the pristine text changed and matches no upstream generation of this file within the last '
            f'{HISTORY_CAP} commits that touched it, so the cause is NOT SEPARATED -- hand-edited, or older still'
        )
    return (
        f'upstream changed the pristine .m; this copy was generated from {generation.describe()} -- '
        f'{_baseline_relation(generation.sha)}'
    )


def insertion_point(example: str) -> str:
    """The function `apply` would insert into, named in the report.

    It is a fact about the Python example that governs what the MATLAB copy
    captures (see `example_function`), and a reader chasing a drifted copy
    should not have to re-derive it.
    """
    try:
        tree = ast.parse((EXAMPLES / example).read_text())
    except (OSError, SyntaxError):
        return '<unreadable>'
    fn = example_function(tree, example)
    return f'{fn.name}()' if fn is not None else f'<no top-level def named {python_function_name(example)}>'


def drift_causes(rel: str, actual: str, source: str, expected: str | None) -> list[str]:
    """EVERY cause of this copy's drift the bytes can establish, not the first one.

    Four causes, four repairs, so the count alone would not be actionable:
    a changed key list is repaired by re-running `apply` and nothing else, a
    call that moved -- the insertion rule or the example's capture point
    changed over an unchanged source -- by `apply` and a MATLAB re-run of that
    example, since its call now runs somewhere else, a changed pristine `.m` by
    `apply` plus the corpus re-run its changed MATLAB implies, and a hand-edit
    needs somebody to decide whether the edit or the generator is right.

    THEY CAN CO-OCCUR, which is why this returns a list. A copy can have an
    insertion point no declared key is visible from AND a pristine `.m` that
    moved underneath it, and the two repairs are unrelated -- one is a Python
    edit, the other a corpus re-run. Reporting the first cause found leaves the
    second undiscovered until somebody re-runs the check after fixing half of
    it, which is exactly the state `verify` exists to make impossible.

    `expected` is the text `apply` would write, or None when `apply` would not
    write this copy at all. Without it the recorded key list has nothing to be
    compared against and is not spoken about; the SOURCE side needs no key list
    and is checked either way.

    Where the bytes cannot separate two causes, this says NOT SEPARATED rather
    than picking the likelier one.
    """
    was_source, was_call = split_block(actual)
    if was_source is None or was_call is None:
        return ['no capture block in the shape this script writes -- hand-edited, or from an older generator']

    pristine = posix_paths(source).splitlines()
    causes = []
    if expected is not None:
        _, now_call = split_block(expected)
        if was_call != now_call:
            causes.append('the manifest key list changed')
        if binding_lines(actual) != binding_lines(expected):
            causes.append('the bindings of capture_bindings.tsv changed')
        # A block that moved over an unchanged source: the insertion rule or the capture point changed
        was_at, now_at = block_index(actual), block_index(expected)
        if was_source == pristine and was_at != now_at:
            causes.append(
                f'the call moved: it follows line {was_at} of the pristine .m, '
                f'and `apply` now puts it after line {now_at}'
            )
    if was_source != pristine:
        causes.append(_source_reason(rel, was_source))
    if expected is not None and not causes:
        causes.append('every line matches, so the difference is line endings or trailing bytes')
    return causes


def join_causes(causes: list[str]) -> str:
    """One cause reads as a sentence; several read as a numbered list.

    The numbering is what makes exhaustiveness VISIBLE. Shown one line, a reader
    cannot tell whether it is the only cause or merely the first one found, and
    has to read this file to find out -- so a single line here MEANS a single
    cause, and anything else says how many there are before it says what they
    are.
    """
    if not causes:
        return 'nothing separable -- the bytes differ and no cause could be established'
    if len(causes) == 1:
        return causes[0]
    numbered = '\n'.join(f'{DETAIL_INDENT}  ({i}) {cause}' for i, cause in enumerate(causes, 1))
    return f'{len(causes)} causes, ALL of them:\n{numbered}'


def read_guarded(path: Path) -> tuple[str | None, str | None]:
    """The file's text, or the reason it would not open. Never both, never neither.

    WHY EVERY PER-FILE READ GOES THROUGH THIS. `verify` walks every copy and
    the pristine `.m` behind each, and a bare `read_text` makes the whole gate
    hostage to any one of them: a DIRECTORY named `x.m` under
    `Validation/matlab-examples/` is returned by `rglob('*.m')`, raises
    `IsADirectoryError`, and would take `verify` down before it printed a line
    or returned an exit code -- every healthy copy unreported because of one
    entry that is not even a file. `scripts/compare_corpus.py` guards its own
    per-file reads for exactly this reason and says so in its module docstring.

    THE NET IS BOUNDED HERE, WHICH IT IS NOT THERE, and the difference is the
    input rather than the taste. `compare_corpus` opens arbitrarily damaged
    binary captures and catches `Exception` because five corruption modes raise
    five unrelated types. This opens text with `errors='replace'`, which cannot
    raise on content: the only way the call fails is I/O. A directory gives
    `IsADirectoryError`, mode 000 gives
    `PermissionError`, a symlink loop gives `OSError` errno 40, a dangling
    symlink `FileNotFoundError`, and a file of undecodable bytes reads back
    clean. All four failures are `OSError`, so `OSError` is the whole set and
    catching wider would be catching a defect in this script by mistake.

    The reason is collapsed onto one line because it is printed under a verdict
    at `DETAIL_INDENT` and `join_causes` may number it; a newline in the middle
    would break the alignment that makes a multi-cause report readable.
    """
    try:
        return path.read_text(errors='replace'), None
    except OSError as err:
        return None, ' '.join(f'{type(err).__name__}: {err}'.split())


def verify(show_all: bool = False) -> int:
    """Re-render every tracked copy from the pristine tree and compare bytes.

    Nothing is written. `render_matlab` is a pure function of (pristine bytes,
    key list, capture function), so this is an exact check and not a heuristic
    one: it reaches the key list through `keys_for`, the capture function
    through `capture_point` and the text through `render_matlab`, the same
    calls `apply` makes, and a difference is therefore drift rather than a
    second implementation disagreeing with the first.

    FIVE VERDICTS, AND THREE OF THEM GATE.

      current       byte-for-byte what `apply` would write today. Silent.
      DRIFTED       it is not, or `apply` would no longer write it at all.
                    EXIT 1 -- the file MATLAB executes has stopped being the
                    file the port is compared against, and every `.mat` under
                    it is a verdict about code that is no longer there.
      orphaned      the pristine `.m` is gone from Spinach-main-live/, so the
                    copy mirrors nothing. EXIT 1.
      unreadable    the copy, or the pristine `.m` it is checked against, would
                    not open. EXIT 1 -- see below.
      unmanifested  the manifest cannot supply the copy's key list -- no roster
                    row, no `capture_keys.tsv` row, a declared key outside the
                    key grammar (`key_parts`), or a Python example that will
                    not parse. EXIT 1 -- see below.

    WHY `unreadable` GATES HERE WHEN IT DOES NOT IN `compare_corpus.py`. The
    sibling gate declines to gate on its unreadable bucket, and is right to: it
    reads captures, a partial HDF5 file is exactly what a `run_capped` kill
    inside `save -v7.3` leaves behind, so a corrupt input is ROUTINE there,
    and a file nobody can read says nothing either way about whether some OTHER
    capture is stale. Both halves of that argument fail here. These are not data products
    but TRACKED SOURCE: `Validation/matlab-examples/` is committed and
    reviewable in a diff, `Spinach-main-live/` is a checkout, and the only
    writer of either is `apply` or git -- no mechanism in this repository
    produces an unreadable one, so the bucket is empty in normal operation and a
    non-empty one means something happened outside the harness. And the fact is
    ABOUT the file that carries it: this check's whole claim is that every
    tracked copy is byte-for-byte what `apply` would write, and a copy nobody
    can read is one that claim has not been established for. Silence there would
    leave a copy free to be arbitrarily wrong behind a green gate, which is the
    failure `verify` exists to end.

    `unmanifested` GATES FOR THAT SAME REASON. That the copy may be in perfect
    order is exactly what has not been established, the argument of the
    paragraph above word for word. Were the bucket only counted, a copy whose
    body had been replaced would book DRIFTED while the manifest can speak for
    it, and pass the moment any ONE of three things is removed -- its roster
    row, its `capture_keys.tsv` row, or the parseability of its Python example.
    The gate could then be switched off ONE FILE AT A TIME by deleting a row
    from a text file, leaving the copy MATLAB actually executes never compared.
    All three causes are things a reader can act on.

    THE VERDICT ORDER IS DELIBERATE. A copy can be orphaned AND unmanifested;
    it is reported orphaned, because a copy whose pristine source is gone cannot
    be regenerated whatever the manifest goes on to say. The detail line says so
    when both hold. `unreadable` is asked SECOND, before the manifest questions
    and before the status branch, for the matching reason: the bytes are what
    every later question is asked about, and a copy that will not open cannot be
    compared however well the manifest speaks for it. Asking it later would let
    an unreadable copy that also lacks a roster row be reported against the
    manifest, which is not the fact worth naming: the bytes are.

    IT DOES NOT REPAIR. Regenerating a drifted copy changes what MATLAB
    executes and so invalidates that example's stored `.mat` -- a corpus re-run,
    not a formatting fix. The repair is a decision, and this reports rather than
    takes it.
    """
    rows = manifest()
    by_m = {row.m_file: row.py for row in read_roster()}

    copies = sorted(GENERATED.rglob('*.m'))
    current: list[str] = []
    drifted: list[tuple[str, str]] = []
    orphaned: list[tuple[str, str]] = []
    unreadable: list[tuple[str, str]] = []
    unmanifested: list[tuple[str, str]] = []

    for path in copies:
        rel = path.relative_to(GENERATED).as_posix()
        example = by_m.get(rel)
        pristine = REFERENCE / rel
        if not pristine.exists():
            note = 'no such file under Spinach-main-live/examples/'
            if example is None or example not in rows:
                note += ', and no manifest row names it either'
            orphaned.append((rel, note))
            continue
        # Both sides, before anything else is asked -- see the docstring on why
        # this precedes the manifest questions rather than following them.
        actual, why_copy = read_guarded(path)
        source, why_pristine = read_guarded(pristine)
        if actual is None or source is None:
            why = []
            if why_copy is not None:
                why.append(f'the copy under {GENERATED.name}/ would not open -- {why_copy}')
            if why_pristine is not None:
                why.append(f'the pristine .m under Spinach-main-live/examples/ would not open -- {why_pristine}')
            unreadable.append((rel, join_causes(why)))
            continue
        if example is None:
            unmanifested.append((rel, 'no roster row names this path'))
            continue
        row = rows.get(example)
        if row is None:
            unmanifested.append((rel, f'{example} is in the roster but not in {KEYS.name}'))
            continue
        if row['status'] != 'OK':
            # `apply` would not write this copy, which is a cause and not the
            # whole account of it: the copy on disk can ALSO be hand-edited, or
            # stale against a pristine `.m` that moved. Both need no key list.
            why = [f'the manifest now says status {row["status"]}, so `apply` would not write this copy']
            why += drift_causes(rel, actual, source, expected=None)
            drifted.append((rel, join_causes(why)))
            continue
        try:
            keys, _dropped = keys_for(example, row)
        except (OSError, SyntaxError, KeyGrammarError) as err:
            unmanifested.append((rel, f'{example} gives up no key list: {type(err).__name__}: {err}'))
            continue
        if not keys:
            # No key list, so nothing to render and nothing to compare the
            # recorded call against. The source side is still checkable -- it
            # needs no keys -- and saying so matters: a reader who repairs only
            # the verdict they were shown repairs half of what is wrong.
            why = [
                f'no declared key is in scope in {insertion_point(example)}, where `apply` inserts, '
                'so `apply` would not write this copy at all'
            ]
            why += drift_causes(rel, actual, source, expected=None)
            drifted.append((rel, join_causes(why)))
            continue

        # `apply` would FAIL a copy with no insertion point rather than write it;
        # the source side needs no rendering and is still checked.
        try:
            bindings = capture_bindings().get(example, [])
            check_bindings(source, keys, bindings)
            expected = render_matlab(source, keys, capture_point(example).matlab_function, bindings)
        except (InsertionPointError, BindingError) as err:
            why = [f'`apply` would not write this copy: {err}']
            why += drift_causes(rel, actual, source, expected=None)
            drifted.append((rel, join_causes(why)))
            continue
        if actual == expected:
            current.append(rel)
        else:
            drifted.append((rel, join_causes(drift_causes(rel, actual, source, expected))))

    for label, items in (
        ('DRIFTED', drifted),
        ('orphaned', orphaned),
        ('unreadable', unreadable),
        ('unmanifested', unmanifested),
    ):
        if not items:
            continue
        print()
        shown = items if show_all else items[:LIST_CAP]
        for rel, why in shown:
            print(f'  {label:12}  {rel}')
            print(f'{DETAIL_INDENT}{why}')
        if len(shown) < len(items):
            print(f'  ... and {len(items) - len(shown)} more {label}; `verify --all` prints every one')

    print()
    print(f'  {len(copies):5d}  copies under {GENERATED.relative_to(ROOT)}')
    print(f'  {len(current):5d}  current')
    print(f'  {len(drifted):5d}  DRIFTED')
    print(f'  {len(orphaned):5d}  orphaned')
    print(f'  {len(unreadable):5d}  unreadable (would not open; GATES -- see the docstring)')
    print(f'  {len(unmanifested):5d}  unmanifested (nothing can validate it; GATES)')
    if not copies:
        # A wiped or mis-pointed tree is otherwise indistinguishable from a
        # perfect one at the exit code, which is the one reading this gate
        # exists to prevent.
        print(f'\n  NOTHING WAS CHECKED: {GENERATED.relative_to(ROOT)} holds no .m at all.')
        return 1
    return 1 if (drifted or orphaned or unreadable or unmanifested) else 0


def main() -> None:
    """Run the subcommand named on the command line; print the usage for none or an unknown one."""
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    action = sys.argv[1]
    if action == 'status':
        status()
    elif action == 'stage':
        # DEST first, then optionally --pristine, which lays no instrumented copy over the template
        destination, flags = sys.argv[2:3], sys.argv[3:]
        if not destination or destination[0].startswith('-') or flags not in ([], ['--pristine']):
            raise SystemExit('usage: instrument_examples.py stage DEST [--pristine]')
        stage(Path(destination[0]), overlay=not flags)
    elif action == 'workdir':
        # Exactly TEMPLATE, REL_M and DEST, in that order
        if len(sys.argv) != 5:
            raise SystemExit('usage: instrument_examples.py workdir TEMPLATE REL_M DEST')
        workdir(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif action == 'verify':
        raise SystemExit(verify(show_all='--all' in sys.argv[2:]))
    elif action in ('plan', 'apply'):
        if len(sys.argv) < 3:
            raise SystemExit(f'usage: instrument_examples.py {action} <batch-file>')
        raise SystemExit(run(Path(sys.argv[2]), dry=(action == 'plan')))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
