"""What does each example declare as its scientific result?

An example's result is what it SHOWS -- which it does by PLOTTING or by
PRINTING, and both have to be read.

Spinach examples mostly plot, and the plotting utilities put the data at a
known argument position:

    plot_1d(spin_system, spectrum, parameters, ...)      data at index 1
    plot_2d(spin_system, spectrum, parameters, ...)      data at index 1
    plot_3d(spin_system, spectrum, parameters, ...)      data at index 1
    plot_uf(spin_system, spectrum_uf, parameters)        data at index 1
    mri_2d_plot(mri, parameters, method, ...)            data at index 0

So "what is plotted" is answered by reading the call, not by guessing from
the variable name. That is the whole basis of this script: it walks the AST
of every example, finds the plotting calls, and reports the names of the
local variables that reach them.

The rest print instead, and are just as much a declared result -- the
`disp([point_pcs_co point_pcs_cu])` at the end of a paramagnetic example is
that example saying what it computed. Plotted keys are preferred where an
example does both, because a printed value is often a diagnostic line rather
than the result; `basis` records which call each key came from, so the
distinction stays visible in the manifest.

    .venv/bin/python scripts/capture_keys.py build    # write the manifest
    .venv/bin/python scripts/capture_keys.py report   # summarise coverage

The output is `Validation/corpus/capture_keys.tsv`, a plain tab-separated
table meant to be read and diffed by humans as much as by machines. It is
the input to instrumentation, and it is deliberately a REVIEWABLE ARTEFACT
rather than something generated inside the instrumenting step: a wrong key
produces a comparison that silently measures the wrong thing, so the choice
of key must be visible in a diff before any example is edited.

    example        the roster path
    status         OK | REVIEW | RANDOM | NOKEYS | NOPAIR
    keys           comma-separated variable names to capture, in call order.
                   The SAME name is used on both sides -- a key survives only
                   if the .m assigns a variable of that name.
    basis          which call each key came from (plot_1d, plot, print, ...)
    dropped        shown quantities that cannot be captured on the MATLAB
                   side: a name the .m does not assign, as it is, and a name
                   the .m holds a cell in, as `name:cell`. Recorded rather
                   than hidden: it is the honest measure of what this example
                   does NOT prove.

STATUS is a verdict about whether the example can be compared at all:

    OK       has plotted keys and a MATLAB counterpart
    RANDOM   named in the hand-kept list NONDET,
             Validation/corpus/nondeterministic_examples.txt: its result
             follows a random draw, a clock or the host, so the two languages
             are not given the same problem and no numeric comparison is
             meaningful. `build` stops if the list is missing
    REVIEW   shows something, but the .m names none of it, or holds all of
             it in cells -- needs a human to read both files and say what
             corresponds to what
    NOKEYS   nothing shown was resolvable to a local variable
    NOPAIR   no .m counterpart in Spinach-main-live/

NOTHING IS MAPPED BY POSITION. The port is near-verbatim and usually keeps
the variable names, but not always -- `spec` became `spectrum`, `traj` became
`Hz_traj`, `[~,D]=eig(...)` became `D_eig`. Pairing the Nth Python key with
the Nth MATLAB one would recover those renames, and would also invent pairs
where the .m builds a quantity inline and never names it. A capture under an
invented mapping compares two unrelated arrays and reports a confident DIFFER
-- worse than not comparing at all.

So a key survives only when the .m assigns the same name, and everything
else is listed in `dropped` for a human to resolve.

A CELL IS NOT A KEY EITHER. `spinach_capture.m` refuses anything that is not
numeric or logical, while Python's hook stacks a list of equal arrays without
complaint, so a key that names a MATLAB cell fails the MATLAB side at its last
line, after the whole simulation has been paid for. Such a key is dropped as
`name:cell`; its numeric elements, `yields{1}`, can be named in an override.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'lib'))

from corpus import read_roster  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'src' / 'spintropy' / 'examples'
MATLAB = ROOT / 'Spinach-main-live' / 'examples'
ROSTER = ROOT / 'Validation' / 'corpus' / 'roster.txt'
TABLE = ROOT / 'Validation' / 'corpus' / 'capture_keys.tsv'
NONDET = ROOT / 'Validation' / 'corpus' / 'nondeterministic_examples.txt'
OVERRIDES = ROOT / 'Validation' / 'corpus' / 'capture_keys.overrides.tsv'

HEADER = ['example', 'status', 'keys', 'basis', 'dropped']

# Which argument carries the data, per plotting function. Read off the
# signatures in src/spintropy/kernel/utilities/, not assumed.
SPINACH_PLOTS = {
    'plot_1d': 1,
    'plot_2d': 1,
    'plot_3d': 1,
    'plot_uf': 1,
    'mri_2d_plot': 0,
    'volplot': 0,
    'molplot': 0,
    'plot_surface': None,
    'grid_plot': None,
    'conc_plot': None,
    'mesh_plot': None,
}

# Matplotlib calls, where every positional argument is data of some kind.
# `plot(x, y)` contributes both: an axis vector is cheap to compare and a
# disagreement in one is a real defect, not noise.
PYPLOT_PLOTS = {
    'plot',
    'imshow',
    'contour',
    'contourf',
    'pcolormesh',
    'scatter',
    'semilogx',
    'semilogy',
    'loglog',
    'bar',
    'stem',
    'stairs',
    'plot_wireframe',
    'plot_trisurf',
}

# Names that are never a scientific result even when they reach a plot call.
NOT_DATA = {
    'ax',
    'axs',
    'fig',
    'figure',
    'plt',
    'np',
    'self',
    'cmap',
    'color',
    'c',
    'label',
    'title',
    'spin_system',
    'parameters',
    'sys',
    'inter',
    'bas',
}

RANDOM_RE = re.compile(
    r'\b(np\.random|numpy\.random|random\.|randn|randi|\brand\(|default_rng|'
    r'RandomState|permutation|shuffle)'
)

#: A MATLAB name or dotted field path, never the tail of a longer one: `sig_ints`, `grid.betas`.
MATLAB_PATH = r'(?<![\w.])([A-Za-z]\w*(?:\.[A-Za-z]\w*)*)'

#: The four forms that show a .m holds a cell in a name: brace indexing, cell2mat of it, and the two constructors.
CELL_FORMS = (
    re.compile(MATLAB_PATH + r'\{'),
    re.compile(r'\bcell2mat\s*\(\s*' + MATLAB_PATH),
    re.compile(MATLAB_PATH + r'\s*=\s*cell\s*\('),
    re.compile(MATLAB_PATH + r'\s*=\s*\{'),
)

#: How `dropped` marks a key the .m holds a cell in.
CELL_MARK = ':cell'


def roster() -> list[tuple[str, str]]:
    """Every roster row as (python path, MATLAB counterpart path).

    Both are needed here, because the two need not be the same string: the
    Python tree and `Spinach-main-live/` can differ in layout whenever upstream
    renames something, so the `.m` name comes from the roster's second column
    rather than from a suffix swap. See scripts/lib/corpus.py.
    """
    return [(row.py, row.m) for row in read_roster(ROSTER)]


def nondeterministic() -> set[str]:
    """The examples of the hand-kept list NONDET, which `build` marks RANDOM.

    Every line that is not blank is one roster path; the list has no header and
    no comment syntax. A missing list is an error and not an empty set: read as
    empty, it would let every example whose result follows a random draw, a
    clock or the host be booked by its keys alone, OK wherever it has some, and
    its two sides compared as though both languages had been given the same
    problem.
    """
    # Refuse a missing list, naming it, before any row is built
    if not NONDET.exists():
        raise SystemExit(f'{NONDET} does not exist; it is tracked, and `build` reads it to mark its examples RANDOM.')
    return {ln.strip() for ln in NONDET.read_text().splitlines() if ln.strip()}


def call_name(node: ast.Call) -> str | None:
    """The called function's bare name, `plot` for both `plot(...)` and `ax.plot(...)`, or None."""
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def string_path(node: ast.AST) -> str | None:
    """`deer_num['deer_trace']` -> `deer_num.deer_trace`, or None if it is not one.

    Only a chain of STRING subscripts rooted at a plain name qualifies. An
    integer or slice subscript is presentational -- `fid[:, 0]` is one column
    of an array that is itself the result -- so it reduces to the base name. A
    string subscript is not: it selects one FIELD out of a
    struct, and the struct as a whole is not a comparable quantity.

    The dotted spelling is MATLAB's, deliberately, because the manifest's
    contract is that the same key names the same thing on both sides. It is
    read back by `instrument_examples.py`, which renders `deer_num.deer_trace`
    into the field access each language spells differently.
    """
    parts: list[str] = []
    while isinstance(node, ast.Subscript):
        index = node.slice
        if not (isinstance(index, ast.Constant) and isinstance(index.value, str)):
            return None
        parts.append(index.value)
        node = node.value
    if not parts or not isinstance(node, ast.Name):
        return None
    return '.'.join([node.id, *reversed(parts)])


def names_in(node: ast.AST) -> list[str]:
    """Local variable names reachable inside a plotted expression.

    `np.real(spectrum)` and `np.abs(fid[:, 0])` both reduce to the underlying
    variable, because the transform is presentational and the thing worth
    comparing is what went into it.

    A STRING subscript is the exception and does not reduce. `powder()` returns
    a struct, so `imag(deer_num.deer_trace)` plots one field of one; reducing
    that to `deer_num` names the container, and a container is exactly what
    neither side can compare -- `spinach_capture` rejects it for dtype object
    in Python and for "is not numeric" in MATLAB, in both cases at the last
    line of the example, after the whole simulation has been paid for.
    """
    found: list[str] = []
    # Breadth-first ast.walk keeps `keys` in the documented order, which a
    # recursive visitor would change; a matched string-subscript chain is
    # skipped by marking its nodes instead
    consumed: set[int] = set()
    for sub in ast.walk(node):
        if id(sub) in consumed:
            continue
        path = string_path(sub)
        if path is not None:
            for inner in ast.walk(sub):
                consumed.add(id(inner))
            if path.split('.', 1)[0] not in NOT_DATA and path not in found:
                found.append(path)
            continue
        if isinstance(sub, ast.Name) and sub.id not in NOT_DATA:
            if sub.id not in found:
                found.append(sub.id)
    return found


def assigned_names(tree: ast.AST) -> set[str]:
    """Every name bound by assignment in the module -- the local variables."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        bound.add(sub.id)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name):
                    bound.add(sub.id)
        elif isinstance(node, ast.For):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name):
                    bound.add(sub.id)
    return bound


def shown_keys(path: Path) -> tuple[list[str], list[str]]:
    """(keys, basis) -- what this example shows, and which call said so.

    Plotted keys first, then printed ones. An example that does both is
    usually plotting its result and printing a diagnostic, so the plotted
    names lead; the basis column keeps the two distinguishable.
    """
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError):
        return [], []

    bound = assigned_names(tree)
    plotted: list[tuple[str, str]] = []
    printed: list[tuple[str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node)
        if name is None:
            continue

        if name in SPINACH_PLOTS:
            index = SPINACH_PLOTS[name]
            args = node.args if index is None else node.args[index : index + 1]
            sink = plotted
        elif name in PYPLOT_PLOTS:
            args = node.args
            sink = plotted
        elif name == 'print':
            args = node.args
            sink = printed
        else:
            continue

        for arg in args:
            for candidate in names_in(arg):
                # Only a variable the example computed, which rejects module
                # references and imported constants; a dotted candidate is tested
                # on its base, since the example assigns `deer_num`, not the field
                if candidate.split('.', 1)[0] in bound:
                    sink.append((candidate, name))

    keys: list[str] = []
    basis: list[str] = []
    for candidate, source in plotted + printed:
        if candidate not in keys:
            keys.append(candidate)
            basis.append(source)
    return keys, basis


def matlab_assigns(m_path: Path) -> set[str]:
    """Names assigned in the .m -- `name=` or `[a,b]=` at statement level."""
    if not m_path.exists():
        return set()
    try:
        text = m_path.read_text(errors='replace')
    except OSError:
        return set()
    bound: set[str] = set()
    # Strip comments so a name mentioned in prose is not counted as assigned.
    lines = [re.sub(r'%.*$', '', ln) for ln in text.splitlines()]
    for ln in lines:
        for m in re.finditer(r'(?<![=~<>!])\b([A-Za-z]\w*)\s*=(?!=)', ln):
            bound.add(m.group(1))
        for m in re.finditer(r'\[([^\]]+)\]\s*=(?!=)', ln):
            for part in m.group(1).split(','):
                part = part.strip()
                if re.fullmatch(r'[A-Za-z]\w*', part):
                    bound.add(part)
    return bound


def matlab_field_paths(m_path: Path) -> set[str]:
    """Dotted field paths written anywhere in the .m -- `deer_num.deer_trace`.

    The companion to `matlab_assigns` for keys that name a struct FIELD. The
    survival rule below will not invent a mapping, and a base-name test would
    be exactly that: `deer_num` being assigned says nothing about whether the
    .m spells the field `deer_trace` or `deerTrace`, and a rendered copy that
    reads a field MATLAB does not have fails at the last line of the example
    with the whole simulation already paid for. Requiring the literal path is
    the same standard the plain-name rule holds itself to, applied one level
    down.

    `.` is also MATLAB's elementwise prefix, so the pattern demands a LETTER
    after the dot: `a.*b` and `a.^2` do not match, and neither does `1.5`.
    """
    if not m_path.exists():
        return set()
    try:
        text = m_path.read_text(errors='replace')
    except OSError:
        return set()
    lines = [re.sub(r'%.*$', '', ln) for ln in text.splitlines()]
    found: set[str] = set()
    for ln in lines:
        for m in re.finditer(r'\b[A-Za-z]\w*(?:\.[A-Za-z]\w*)+\b', ln):
            found.add(m.group(0))
    return found


def matlab_code(line: str) -> str:
    """One line of a .m with only its code left: comments cut, the inside of each quoted string removed.

    A `%` starts a comment and a `...` continuation ends the code, unless
    either sits inside a string. A single quote is a transpose when it
    directly follows a name, a number, a closing bracket, a dot or another
    quote, and opens a string anywhere else, after a space included, as in
    `case 'abc'` and `{'a' 'b'}`; a doubled quote inside a string is a quote
    character of that string. A double quote always opens a string. The
    quotes themselves are kept, so `title('T_{1}')` reads `title('')`.
    """
    kept: list[str] = []
    quote = ''
    position = 0
    while position < len(line):
        character = line[position]

        # Inside a string: a doubled quote is part of it, a single one closes it
        if quote:
            if character == quote and line[position + 1 : position + 2] == quote:
                position += 2
                continue
            if character == quote:
                quote = ''
                kept.append(character)
            position += 1
            continue

        # A comment, or the text after a continuation, is not code
        if character == '%' or line.startswith('...', position):
            break

        # A quote opens a string unless it directly follows a value, where it is a transpose
        before = line[position - 1] if position else ''
        if character == '"' or (character == "'" and not (before.isalnum() or before in "_)]}.'")):
            quote = character
        kept.append(character)
        position += 1
    return ''.join(kept)


def matlab_cells(m_path: Path) -> set[str]:
    """Names and dotted field paths the .m holds a CELL in -- `sig_ints`, `yields`.

    The capture hook in MATLAB refuses any cell (module docstring), so a key
    in this set cannot be captured whole there. A name counts when the .m
    builds a cell into it, `x = cell(...)` or `x = {...}`, or uses it as one,
    `x{...}` or `cell2mat(x...)`. The uses are what find a cell that comes back
    from a call: `[yields,grid]=powder(...)` says nothing about the type of
    `yields`, and `cell2mat(yields)` does.

    The whole file is read, as `matlab_assigns` reads it, through
    `matlab_code`, so that a comment or a label such as 'T_{1}' names nothing.
    """
    if not m_path.exists():
        return set()
    try:
        text = m_path.read_text(errors='replace')
    except OSError:
        return set()

    # Every name or path that any of the four forms shows to be a cell
    found: set[str] = set()
    for line in text.splitlines():
        code = matlab_code(line)
        for form in CELL_FORMS:
            found.update(match.group(1) for match in form.finditer(code))
    return found


def overrides() -> dict[str, list[str]]:
    """Hand-chosen keys, which win over the derived ones.

    The manifest is generated, so a deliberate choice made by editing it is
    reverted on the next build, and the two sides can then capture different
    keys. Overrides live in their own file so they survive a rebuild and so
    the reason is recorded beside them.
    """
    path = OVERRIDES
    if not path.exists():
        return {}
    out: dict[str, list[str]] = {}
    for ln in path.read_text().splitlines()[1:]:
        ln = ln.split('#', 1)[0].strip()
        if not ln:
            continue
        fields = ln.split('\t')
        if len(fields) < 2:
            continue
        out[fields[0]] = [k for k in fields[1].split(',') if k]
    return out


def build() -> None:
    """Derive every roster example's keys and status, write the manifest, and summarise it."""
    nondet = nondeterministic()
    forced = overrides()
    rows = []
    for example, counterpart in roster():
        py = EXAMPLES / example
        m = MATLAB / (counterpart[: -len('.py')] + '.m')

        found, basis_all = shown_keys(py)
        ml_bound = matlab_assigns(m) if m.exists() else set()
        ml_paths = matlab_field_paths(m) if m.exists() else set()
        ml_cells = matlab_cells(m) if m.exists() else set()

        if example in forced:
            # An override is a decision, not a suggestion: it replaces the
            # derived list wholesale and is not filtered against the .m, which
            # is what lets it name a key the heuristic could not find.
            keys = forced[example]
            rows.append(
                {
                    'example': example,
                    'status': 'NOPAIR' if not m.exists() else 'OK',
                    'keys': ','.join(keys),
                    'basis': 'override',
                    'dropped': '-',
                }
            )
            continue

        # A key survives only if the .m assigns THE SAME NAME, or for a dotted key
        # writes that exact field path (matlab_field_paths says why the base name
        # is not enough); nothing is mapped by position (module docstring). A key
        # the .m holds a cell in is dropped, marked as one
        keys, basis, dropped = [], [], []
        for k, b in zip(found, basis_all):
            if not m.exists():
                survives = True
            elif '.' in k:
                survives = k in ml_paths
            else:
                survives = k in ml_bound
            if not survives:
                dropped.append(k)
            elif k in ml_cells:
                dropped.append(k + CELL_MARK)
            else:
                keys.append(k)
                basis.append(b)

        if not m.exists():
            status = 'NOPAIR'
        elif example in nondet:
            status = 'RANDOM'
        elif not found:
            status = 'NOKEYS'
        elif not keys:
            # Everything this example shows is built inline, renamed or held in
            # a cell in the .m. Instrumentable only after someone reads both
            # files and says what corresponds to what.
            status = 'REVIEW'
        else:
            status = 'OK'

        rows.append(
            {
                'example': example,
                'status': status,
                'keys': ','.join(keys) if keys else '-',
                'basis': ','.join(basis) if basis else '-',
                'dropped': ','.join(dropped) if dropped else '-',
            }
        )

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text('\t'.join(HEADER) + '\n' + '\n'.join('\t'.join(r[c] for c in HEADER) for r in rows) + '\n')
    print(f'wrote {TABLE.relative_to(ROOT)} ({len(rows)} examples)')
    summarise(rows)


def read_table() -> list[dict[str, str]]:
    """The manifest's rows, keyed by its header."""
    if not TABLE.exists():
        raise SystemExit(f'{TABLE.relative_to(ROOT)} does not exist -- run `build` first.')
    lines = TABLE.read_text().splitlines()
    head = lines[0].split('\t')
    return [dict(zip(head, ln.split('\t'))) for ln in lines[1:] if ln.strip()]


def summarise(rows: list[dict[str, str]]) -> None:
    """Print the count of each status, how many OK rows dropped keys, and the commonest keys."""
    status: dict[str, int] = {}
    for r in rows:
        status[r['status']] = status.get(r['status'], 0) + 1
    print('\nSTATUS')
    for k in ('OK', 'REVIEW', 'RANDOM', 'NOKEYS', 'NOPAIR'):
        if k in status:
            print(f'  {status[k]:5d}  {k}')

    usable = [r for r in rows if r['status'] == 'OK']
    clean = [r for r in usable if r['dropped'] == '-']
    partial = [r for r in usable if r['dropped'] != '-']
    print('\nOF THE OK ROWS')
    print(f'  {len(clean):5d}  every shown quantity is capturable on both sides')
    print(f'  {len(partial):5d}  some keys dropped (built inline, renamed or held in a cell in the .m)')
    print(f'  {sum(len(r["keys"].split(",")) for r in usable):5d}  keys total to capture')

    counts: dict[str, int] = {}
    for r in usable:
        for k in r['keys'].split(','):
            counts[k] = counts.get(k, 0) + 1
    print('\nMOST COMMON KEYS (OK rows)')
    for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:15]:
        print(f'  {n:5d}  {k}')


def main() -> None:
    """Run `build` (the default) or `report`, and print the usage for anything else."""
    action = sys.argv[1] if len(sys.argv) > 1 else 'build'
    if action == 'build':
        build()
    elif action == 'report':
        summarise(read_table())
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
