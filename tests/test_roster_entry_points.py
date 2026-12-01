"""No roster example's entry function needs an argument, because a corpus run passes none.

WHY THIS TEST EXISTS. A corpus run calls each roster example's function with no
argument, on both sides. MATLAB's harness, scripts/matlab_benchmarks/run_example.m,
hands the function file to run(), which calls it bare; scripts/run_example.py
executes the `.py` as `__main__`, whose guard calls the function bare. So a
function that needs an argument is a helper and not an example. On the roster,
such a helper fails on the MATLAB side, "Not enough input arguments.", and can
PASS on the Python side having run nothing, when its `.py` defines the function
and has no `__main__` block. fundamentals/derivative_tests/dirdiff_test_system,
the fixture that ten dirdiff_* examples call with a formalism, is such a helper,
and is off the roster and both runtime tables for that reason.

WHAT IT CHECKS. Every row of Validation/corpus/roster.txt, read by
scripts/lib/corpus.py's own reader, names a `.py` under src/spintropy/examples/,
which is parsed with `ast` and never imported or run:

  (a) the `.py` defines, at module level, the function named after its file:
      the one a corpus run calls;
  (b) no such definition has a parameter without a default, whether
      positional-only, positional-or-keyword or keyword-only. `*args` and
      `**kwargs` need nothing.

The reader (b) rests on is held to signatures whose answer is not in doubt, so
that a reader that found nothing could not make (b) pass.

WHAT IT DOES NOT CHECK. The `.m`: MATLAB has no default values in a signature,
and a parameter is optional when the body tests `nargin` or `exist` before
reading it, which a static read cannot settle. The `.py` carries the `.m`'s
answer as a default, as the four roster examples that take a parameter
(comm_gpu, mult_gpu, woods_saxon and rlc_response_1) do. Nor does it check that
the `.py`'s `__main__` block calls the function: one roster `.py`,
dnp_liq/jdnp/system_specification's, has no `__main__` block.

WHICH ROSTER IS READ. This repository's, or the file named by the environment
variable ROSTER_UNDER_TEST, which is how the test is shown to fail on an older
roster. The examples are always this repository's.

It is not part of the spintropy package's own suite, because it reads
Validation/ and imports scripts/lib/corpus.py, neither of which ships with
the package.
"""

from __future__ import annotations

import ast
import functools
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from _paths import EXAMPLES, MATLAB_EXAMPLES, ROOT

sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))

from corpus import py_paths  # noqa: E402

#: The roster under test: this repository's, or an older one that ROSTER_UNDER_TEST names.
ROSTER = Path(os.environ.get('ROSTER_UNDER_TEST', str(ROOT / 'Validation' / 'corpus' / 'roster.txt')))


def required_parameters(definition: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """The parameters a call with no argument leaves without a value, in the order the signature names them."""
    # Defaults fill the last positional parameters, positional-only ones included
    arguments = definition.args
    positional = [*arguments.posonlyargs, *arguments.args]
    required = [parameter.arg for parameter in positional[: len(positional) - len(arguments.defaults)]]

    # Each keyword-only parameter has a default of its own, or None in its place where it has none
    required += [
        parameter.arg for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults) if default is None
    ]
    return required


@functools.cache
def roster_rows() -> tuple[str, ...]:
    """The roster's Python column, in file order, as the corpus tooling reads it."""
    # An empty roster would leave the checks below nothing to fail on
    rows = tuple(py_paths(ROSTER))
    assert rows, f'{ROSTER} holds no row'
    return rows


@functools.cache
def entry_definitions(row: str) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    """The module-level definitions of the function named after the row's `.py`, read with `ast`, never run."""
    # The function a corpus run calls carries the file's name
    source = EXAMPLES / row
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    return tuple(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == Path(row).stem
    )


def test_the_reader_finds_each_parameter_without_a_default_and_nothing_else() -> None:
    """The reader (b) rests on, held to signatures whose answer is not in doubt.

    A reader that reported nothing would make (b) pass on any roster, so the
    finds matter as much as the refusals.
    """
    # Each signature, with the parameters a bare call leaves without a value
    cases = {
        'def entry(): pass': [],
        'def entry(formalism: str) -> tuple[dict, int]: pass': ['formalism'],
        'def entry(device_id=0): pass': [],
        'def entry(mass_number=20, level_number=5): pass': [],
        'def entry(first, second=2): pass': ['first'],
        'def entry(first, /, second=2): pass': ['first'],
        'def entry(first=1, /, second=2): pass': [],
        'def entry(first, /, second): pass': ['first', 'second'],
        'def entry(*, key): pass': ['key'],
        'def entry(*, key=None): pass': [],
        'def entry(*args, **kwargs): pass': [],
        'def entry(first, *args, key, other=1, **kwargs): pass': ['first', 'key'],
        'async def entry(first): pass': ['first'],
    }

    # Every signature read as the guard reads a roster example's
    wrong: dict[str, list[str]] = {}
    for signature, expected in cases.items():
        definition = ast.parse(signature).body[0]
        assert isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)), signature
        found = required_parameters(definition)
        if found != expected:
            wrong[signature] = found
    assert not wrong, f'the reader got these wrong (signature: what it found): {wrong}'


def test_every_roster_row_names_a_py_that_defines_its_entry_function() -> None:
    """(a) Each roster row's `.py` exists and defines, at module level, the function named after it."""
    # A row whose .py is missing gives (b) no file to read
    missing = [row for row in roster_rows() if not (EXAMPLES / row).is_file()]
    assert not missing, f'roster rows with no .py under {EXAMPLES}: {missing}'

    # A row whose .py does not define the function gives (b) no signature to read
    undefined = [row for row in roster_rows() if not entry_definitions(row)]
    assert not undefined, f'roster rows whose .py defines no module-level function named after its file: {undefined}'


def test_no_roster_entry_function_takes_a_required_argument() -> None:
    """(b) A corpus run calls every roster example with no argument, so none may need one."""
    # Each row's entry function, with the parameters a bare call would leave without a value
    offenders: dict[str, list[str]] = {}
    for row in roster_rows():
        for definition in entry_definitions(row):
            required = required_parameters(definition)
            if required:
                offenders[row] = required
    assert not offenders, (
        f'{ROSTER} names functions that need an argument, which a corpus run never passes '
        f'(row: parameters): {offenders}. Such a function is a helper, not an example: take its row off '
        "roster.txt and both runtime tables, as dirdiff_test_system's left them on 2026-10-29, or, "
        "if its .m runs without the argument, give the parameter the default the .m's body supplies."
    )


#: The helper that left the roster, by the roster's Python key.
HELPER_ROW = 'fundamentals/derivative_tests/dirdiff_test_system.py'


def test_the_helper_needs_its_argument_on_both_sides_and_is_off_the_roster() -> None:
    """The failing call itself, read from the `.m` and made on the `.py`, independently of the `ast` reader.

    MATLAB's `run()` and the `.py`'s `__main__` both call the function bare. The
    `.m` declares `formalism` and reads it in `grumble(formalism)` with no
    `nargin` or `exist` test, so the bare call fails there; the `.py` takes the
    same parameter with no default, so the bare call fails here too. Such a
    function cannot be a roster row.
    """
    # The .m's own signature names the argument, and nothing in its body lets it be absent
    matlab_source = (MATLAB_EXAMPLES / HELPER_ROW).with_suffix('.m').read_text(encoding='utf-8')
    signature = next(line for line in matlab_source.splitlines() if line.startswith('function '))
    assert signature.replace(' ', '').endswith('=dirdiff_test_system(formalism)'), signature
    assert 'nargin' not in matlab_source and 'exist(' not in matlab_source

    # The .py's bare call is refused before its body runs
    from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system

    # Through a name typed Any, so the deliberately incomplete call is made at run time and not refused by mypy
    bare_call: Any = dirdiff_test_system
    with pytest.raises(TypeError, match='formalism'):
        bare_call()

    # So the corpus, which makes only the bare call, does not name it
    assert HELPER_ROW not in roster_rows()


@pytest.mark.parametrize('table', ['spintropy_runtimes.tsv', 'matlab_runtimes.tsv'])
def test_each_runtime_table_holds_exactly_the_roster_rows_in_roster_order(table: str) -> None:
    """A row taken off the roster leaves both runtime tables with it, and no other row moves."""
    # The table's example column, its header apart
    lines = (ROOT / 'Validation' / table).read_text(encoding='utf-8').splitlines()
    assert lines[0].split('\t')[0] == 'example', lines[0]
    keys = tuple(line.split('\t')[0] for line in lines[1:] if line.strip())
    assert keys == roster_rows(), (
        f'{table} and {ROSTER} disagree: only in the table {sorted(set(keys) - set(roster_rows()))}, '
        f'only in the roster {sorted(set(roster_rows()) - set(keys))}'
    )
