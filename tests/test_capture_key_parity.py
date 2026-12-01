"""One instrumentation batch: both sides capture the same names, from where the result is.

WHY THIS TEST EXISTS. The parity comparison joins the two languages BY KEY
NAME. A name captured on one side only is a KEY_MISMATCH manufactured by the
tooling; a MATLAB call that sits in the wrong function, or names a variable
that function never binds, stops MATLAB with "Unrecognized function or
variable" at the very end of a long run; and a cell element indexed
differently on the two sides compares two different quantities under one
name, which reads as a physics DIFFER rather than as a tooling defect. Nothing
evaluates the MATLAB call before a corpus run reaches it, so these are checked
statically, for every example the batch instruments. The batch is the 31
examples instrumented together and the 12 marked RANDOM with them; its plan is
the list of names each was to capture, transcribed below.

For each of the batch's 31 OK rows, one parametrised case per assertion:

  (a) the keyword names of every `spinach_capture` call in the `.py` (read with
      `ast`) equal the names in the tracked copy's capture block (taken out by
      `instrument_examples.split_block`), and both equal the names the plan
      lists for that example;
  (b) the column-0 MATLAB function whose span holds the block is the one named
      after the file -- for top_q_nutation_ensemble_b1_r it is
      top_field_profile_b1_r, its capture point -- and the block sits
      immediately before that function's closing `end`, the last line of its
      span that is `end` alone;
  (d) every expression the block passes has a base name bound in that function:
      a parameter, or in its body a `name=` / `name(..)=` / `name{..}=`
      assignment, a `[..]=` list, or a `load` of that name, with `%` comments
      outside quoted strings stripped first (an output named in the signature
      is not bound until the body assigns it);
  (e) each Python keyword's value is the MATLAB expression of the same name in
      the plan's Python spelling: a cell index `{k}` is `[k-1]` and a field
      `.f` is `['f']`. This one goes BEYOND the plan's four, and says so: (a)
      to (d) all pass for a Python call that captures `answers[0]['obs']` under
      the name `answers_2_obs`, and dimer_exchange_types' four `answers{n}.obs`
      have one shape, so not even a SHAPE_MISMATCH would show it.

and for each of the 12 rows the batch marks RANDOM instead of instrumenting:

  (c) no `spinach_capture` call in the `.py`, no copy, and manifest status
      RANDOM.

WHAT THE ASSERTIONS REST ON. Not on the generator's code: on the plan's own
name lists, transcribed below; on Python's `ast`; and on a static MATLAB lexer
(`strip_comment`, `function_spans`, `bound_in`), which joins a signature
continued with `...`. Only `split_block`, the generator's own inverse
of its insertion, is borrowed, and (b) locates the block independently of it.

WHAT IT DOES NOT PROVE. That MATLAB evaluates the call (a capturing run of the
corpus does), or that the two sides' values agree
(`scripts/compare_corpus.py`).

WHICH TREE IS READ. That of the repository named by the environment variable
B4_TEST_ROOT, by default this one: its src/spintropy/examples/,
Validation/matlab-examples/, Validation/corpus/ and scripts/. A mutation run
points it at a private tree. Run this file in a pytest process of its own when
B4_TEST_ROOT is set: the generator is imported by name, and the module-level
check below refuses to collect if a module of that name was already imported
from another root.

It is a test of the capture harness, not of the package: it imports a harness
script and reads Validation/.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from _paths import ROOT

#: The repository whose tree is read: this one, or a private tree a mutation run builds.
TEST_ROOT = Path(os.path.abspath(os.environ.get('B4_TEST_ROOT', str(ROOT))))

if not (TEST_ROOT / 'scripts' / 'instrument_examples.py').is_file():
    raise RuntimeError(f'B4_TEST_ROOT={TEST_ROOT} holds no scripts/instrument_examples.py')

sys.path.insert(0, str(TEST_ROOT / 'scripts'))
sys.path.insert(0, str(TEST_ROOT / 'scripts' / 'lib'))

import instrument_examples as ie  # noqa: E402

# A module of this name imported earlier in the same session from another root
# would be served from the cache in place of the one named.
if Path(ie.__file__).parent != TEST_ROOT / 'scripts':
    raise RuntimeError(
        f'instrument_examples was imported from {ie.__file__}, not from {TEST_ROOT / "scripts"}: '
        'run this file in a pytest process of its own when B4_TEST_ROOT is set'
    )

#: The inputs every assertion reads, in the tree under test.
EXAMPLES = TEST_ROOT / 'src' / 'spintropy' / 'examples'
COPIES = TEST_ROOT / 'Validation' / 'matlab-examples'
MANIFEST = TEST_ROOT / 'Validation' / 'corpus' / 'capture_keys.tsv'
ROSTER = TEST_ROOT / 'Validation' / 'corpus' / 'roster.txt'

#: The folders several of the batch's examples share.
GIANT_SPIN = 'giant_spin/case_studies/ho_twelfth_rank'
CIRCUIT_QED = 'quantum_tech/circuit_qed'
SMELKO = 'optimal_control/case_studies/Smelko_ChemRxiv_2026'
TOSNER = 'optimal_control/case_studies/Tosner_JMR_2009'

#: The five dnp_sol field profiles, which capture the computed profile beside the offset grid.
FIELD_PROFILES = (
    'dnp_sol/beam_dnp/beam_field_profile.py',
    'dnp_sol/novel_dnp/novel_field_profile.py',
    'dnp_sol/top_dnp/top_field_profile.py',
    'dnp_sol/tppm_dnp/tppm_field_profile.py',
    'dnp_sol/xix_dnp/xix_field_profile.py',
)

#: Every OK row of the batch, with the names its call captures on both sides: the plan's list.
EXPECTED_NAMES: dict[str, tuple[str, ...]] = {
    f'{GIANT_SPIN}/mn3_trimer_levels.py': ('fields', 'levels_1', 'levels_2', 'levels_3'),
    f'{GIANT_SPIN}/mn3_trimer_magn.py': ('answers_1_field', 'm_eq', 'answers_1_obs', 'answers_2_obs'),
    f'{GIANT_SPIN}/dimer_exchange_types.py': (
        'answers_1_field',
        'answers_1_obs',
        'answers_1_obs_eq',
        'answers_2_obs',
        'answers_2_obs_eq',
        'answers_3_obs',
        'answers_3_obs_eq',
        'answers_4_obs',
        'answers_4_obs_eq',
    ),
    f'{GIANT_SPIN}/ho_pzdo4_profiles.py': (
        'answers_1_t',
        'answers_1_field',
        'answers_1_obs',
        'answers_2_t',
        'answers_2_field',
        'answers_2_obs',
        'answers_3_t',
        'answers_3_field',
        'answers_3_obs',
        'answers_4_t',
        'answers_4_field',
        'answers_4_obs',
    ),
    f'{GIANT_SPIN}/ho_pzdo4_powder.py': ('fields', 'm_avg', 'm_eq'),
    'esr_sol_pulsed/mas_diamond_p1.py': ('spectra',),
    'optimal_control/distortions/kernel_estimation/kernel_from_transm.py': ('freq_axis_ghz', 'amp', 't', 'h'),
    'parahydrogen/case_studies/hyperpolarised_deuterium/bubble_pulse_acquire.py': ('spectrum',),
    'singlet_states/eigenstate_analysis.py': ('evals_h',),
    f'{CIRCUIT_QED}/cavity_binomial_safe.py': (
        'detunings',
        'rates',
        'delta_bd',
        'rates_off',
        'time_axis',
        're_grid',
        'im_grid',
    ),
    f'{CIRCUIT_QED}/cavity_dual_rail_safe.py': ('detunings', 'rates', 'rates_off'),
    f'{CIRCUIT_QED}/cavity_fock_grape_a.py': ('fids',),
    f'{CIRCUIT_QED}/cavity_fock_grape_b.py': ('coeffs', 'pulse', 'fid', 'time_axis'),
    f'{CIRCUIT_QED}/cavity_safe_dephasing.py': ('freqs', 'time_axis', 'omega0', 'omega0_an', 'tphi_driven'),
    f'{CIRCUIT_QED}/cross_resonance.py': ('time_axis', 'bloch'),
    f'{CIRCUIT_QED}/fluxonium_spectrum.py': (
        'flux_pts',
        'levels',
        'f01',
        'phi_grid',
        'potential',
        'energies',
        'densities',
    ),
    f'{CIRCUIT_QED}/parametric_beam_splitter.py': ('time_axis', 'pops', 'rate_numer', 'rate_theory'),
    f'{CIRCUIT_QED}/resonator_decay.py': ('time_axis', 'pops_fock', 'pops_coh', 'n_fock', 'n_coh', 'n_eq'),
    f'{CIRCUIT_QED}/transmon_drag.py': ('pulse_params', 'fids', 'pops', 'time_axis'),
    f'{CIRCUIT_QED}/transmon_stark_ramp.py': ('ramp_times', 'infid'),
    f'{CIRCUIT_QED}/transmon_two_photon.py': ('pulse', 'pops'),
    **{example: ('offsets', 'field_prof') for example in FIELD_PROFILES},
    'nmr_liquids/gcosy90_strychnine.py': ('spectrum',),
    'relaxation_theory/trosy_methyl.py': ('spectrum',),
    'extremes/fluoroisooctane.py': ('spectrum',),
    'dnp_sol/steady_state/top_q_nutation_ensemble_b1_r.py': ('nu', 'offsets', 'dnp'),
    'optimal_control/features_bss.py': ('fid_corr', 'fid_off'),
}

#: The function a copy's call sits in, where it is not the one named after the file: top_q's capture point.
EXPECTED_FUNCTION = {'dnp_sol/steady_state/top_q_nutation_ensemble_b1_r.py': 'top_field_profile_b1_r'}

#: The rows the batch marks RANDOM instead of instrumenting: their results follow a random draw on each side.
RANDOM_ROWS = (
    'fundamentals/tensor_structures/amensum_test_1.py',
    f'{CIRCUIT_QED}/transmon_grape_leakage.py',
    'fundamentals/derivative_tests/difdiff_bs_rect.py',
    'optimal_control/bloch_siegert/bloch_siegert_a.py',
    'optimal_control/bloch_siegert/bloch_siegert_b.py',
    'optimal_control/bloch_siegert/coote_badcop.py',
    'optimal_control/bloch_siegert/coote_goodcop.py',
    f'{SMELKO}/ct_selective.py',
    f'{SMELKO}/mq_conversion.py',
    f'{SMELKO}/mq_excitation.py',
    f'{TOSNER}/bb_inversion_pulse.py',
    f'{TOSNER}/bb_refocusing_pulse.py',
)

#: The OK rows in a stable order, one parametrised case each.
OK_ROWS = sorted(EXPECTED_NAMES)

#: A MATLAB continuation, `...` and anything after it, at the end of a line of the call.
CONTINUATION = re.compile(r'\s*\.\.\..*$')

#: The whole call once its lines are joined: what the parentheses hold.
CALL = re.compile(r'spinach_capture\((.*)\);')

#: The quoted name of one name-value pair.
QUOTED_NAME = re.compile(r"'([A-Za-z]\w*)'")

#: A line that is `end` alone.
END = re.compile(r'\s*end\s*')

#: A column-0 MATLAB function line: the name it declares, after any outputs, and its parameter list.
FUNCTION_HEAD = re.compile(r'function\s+(?:(?:\[[^\]]*\]|\w+)\s*=\s*)?(\w+)\s*(\(([^)]*)\)?)?')

#: A key expression as the plan's grammar writes it: a name, then 1-based cell indices {k} and fields .field.
KEY_EXPRESSION = re.compile(r'([A-Za-z]\w*)((?:\{[1-9][0-9]*\}|\.[A-Za-z]\w*)*)')

#: One accessor of a key expression: a cell index (group 1) or a field (group 2).
ACCESSOR = re.compile(r'\{([1-9][0-9]*)\}|\.([A-Za-z]\w*)')


class MatlabCapture(NamedTuple):
    """A tracked copy's capture call: its lines, where the call sits in them, and its name-value pairs."""

    lines: list[str]
    call_start: int
    call_stop: int
    pairs: list[tuple[str, str]]


class FunctionSpan(NamedTuple):
    """One column-0 MATLAB function: its name, its lines [start, stop), and its parameters."""

    name: str
    start: int
    stop: int
    parameters: tuple[str, ...]


@functools.cache
def counterparts() -> dict[str, str]:
    """Each roster row's `.m`, relative to examples/, by its `.py` path: the roster's second column, suffix swapped."""
    # Both columns carry the .py suffix, and a blank line is not a row
    rows = {}
    for line in ROSTER.read_text().splitlines():
        if not line.strip():
            continue
        python_path, matlab_path = line.split('\t')
        rows[python_path] = matlab_path[: -len('.py')] + '.m'
    return rows


@functools.cache
def manifest_rows() -> dict[str, dict[str, str]]:
    """capture_keys.tsv of the tree under test, by example."""
    # The header names the columns of every row after it
    lines = MANIFEST.read_text().splitlines()
    header = lines[0].split('\t')
    rows = [dict(zip(header, line.split('\t'))) for line in lines[1:] if line.strip()]
    return {row['example']: row for row in rows}


def capture_calls(example: str) -> list[ast.Call]:
    """Every call of spinach_capture in the example's `.py`, by its bare name or as an attribute."""
    # Every call node anywhere in the module, nested functions included
    tree = ast.parse((EXAMPLES / example).read_text())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if isinstance(callee, ast.Name) and callee.id == 'spinach_capture':
            calls.append(node)
        elif isinstance(callee, ast.Attribute) and callee.attr == 'spinach_capture':
            calls.append(node)
    return calls


def python_capture(example: str) -> dict[str, str]:
    """The keyword names over every capture call in the `.py`, each with its value as Python source."""
    captured: dict[str, str] = {}
    for call in capture_calls(example):
        # A positional argument or a ** expansion names nothing the comparison could join on
        assert not call.args, f'{example}: the call on line {call.lineno} passes a positional argument'
        for keyword in call.keywords:
            assert keyword.arg is not None, f'{example}: the call on line {call.lineno} passes a ** expansion'
            assert keyword.arg not in captured, f'{example}: {keyword.arg} is captured by two calls'
            captured[keyword.arg] = ast.unparse(keyword.value)
    return captured


def matlab_capture(example: str) -> MatlabCapture:
    """The tracked copy's capture call: split out by `split_block`, located and parsed here."""
    copy = COPIES / counterparts()[example]
    assert copy.is_file(), f'{example} has no tracked copy at {copy}'
    text = copy.read_text()

    # The call lines, as the generator's own inverse takes them out of the copy
    _, call_lines = ie.split_block(text)
    assert call_lines, f'{copy.name}: no capture block in the shape `apply` writes'

    # Where the call sits: the one line of the copy that opens it
    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if 'spinach_capture(' in line]
    assert len(starts) == 1, f'{copy.name}: {len(starts)} lines call spinach_capture, where `apply` writes one'
    call_start = starts[0]
    call_stop = call_start + len(call_lines)
    assert lines[call_start:call_stop] == call_lines, f'{copy.name}: split_block returned other lines than the call'

    # The call's name-value pairs, with each continuation removed and the lines joined
    joined = ' '.join(CONTINUATION.sub('', line).strip() for line in call_lines)
    call = CALL.fullmatch(joined)
    assert call is not None, f'{copy.name}: the call does not read spinach_capture(...); -- {joined}'
    tokens = [token.strip() for token in call.group(1).split(',')]
    assert len(tokens) % 2 == 0, f'{copy.name}: the call passes an odd number of arguments -- {joined}'
    pairs = []
    for name_token, expression in zip(tokens[0::2], tokens[1::2]):
        quoted = QUOTED_NAME.fullmatch(name_token)
        assert quoted is not None, f'{copy.name}: {name_token} is not a quoted name'
        pairs.append((quoted.group(1), expression))
    return MatlabCapture(lines, call_start, call_stop, pairs)


def strip_comment(line: str) -> str:
    """Drop a MATLAB `%` comment, leaving a `%` inside a quoted string alone.

    A quote opens a string unless it follows a name, a closing bracket, a dot or
    another quote, where MATLAB reads it as a transpose.
    """
    kept, in_string, previous = [], False, ''
    for character in line:
        # Inside a string, keep everything up to and including the closing quote
        if in_string:
            kept.append(character)
            if character == "'":
                in_string = False
            previous = character
            continue
        if character == '%':
            break
        if character == "'" and not (previous.isalnum() or previous in "_)]}.'"):
            in_string = True
        kept.append(character)
        if not character.isspace():
            previous = character
    return ''.join(kept)


def function_spans(lines: list[str]) -> list[FunctionSpan]:
    """Every column-0 function, each running to the next one or to the end of the file, with its parameters."""
    heads = []
    for index, line in enumerate(lines):
        head = FUNCTION_HEAD.match(line)
        if head is None:
            continue

        # A signature continued with ... onto further lines is read whole
        signature, last = line, index
        while '...' in strip_comment(lines[last]) and last + 1 < len(lines):
            last += 1
            signature += ' ' + lines[last]
        parameter_list = re.search(r'\(([^)]*)\)', signature[signature.index(head.group(1)) :])
        names = parameter_list.group(1).replace('...', ' ').split(',') if parameter_list else []
        heads.append((head.group(1), index, tuple(name.strip() for name in names if name.strip())))

    # Each function's span ends where the next column-0 function begins
    spans = []
    for position, (name, start, parameters) in enumerate(heads):
        stop = heads[position + 1][1] if position + 1 < len(heads) else len(lines)
        spans.append(FunctionSpan(name, start, stop, parameters))
    return spans


def bound_in(code: str, name: str) -> str | None:
    """How `code` binds `name` -- an assignment, a `[..]=` list or a load -- or None if it does not."""
    # name=, name(..)= or name{..}=, but not name== and not a field of something else
    assignment = re.compile(r'(?<![\w.])' + name + r'\s*(?:\([^=;]*?\)|\{[^=;]*?\})?\s*=(?!=)')
    if assignment.search(code):
        return 'assigned'

    # One of the outputs of a [..]= list
    for outputs in re.finditer(r'\[([^\]]+)\]\s*=(?!=)', code):
        if name in [part.strip() for part in re.split(r'[,\s]+', outputs.group(1))]:
            return 'assigned in a [..]= list'

    # Named in a load
    if re.search(r"load\([^)]*'" + name + r"'", code):
        return 'loaded'
    return None


def holding_span(capture: MatlabCapture) -> FunctionSpan:
    """The one column-0 function whose span holds the capture call."""
    # Exactly one span may hold it, since the spans tile the file from the first function line on
    holding = [span for span in function_spans(capture.lines) if span.start < capture.call_start < span.stop]
    assert len(holding) == 1, f'{len(holding)} column-0 functions hold the call on line {capture.call_start + 1}'
    return holding[0]


def python_spelling(expression: str) -> str | None:
    """The plan's Python spelling of a MATLAB key expression: `{k}` is `[k-1]`, `.f` is `['f']`; None off-grammar."""
    # An expression outside the grammar has no Python spelling
    parsed = KEY_EXPRESSION.fullmatch(expression)
    if parsed is None:
        return None

    # The name, then each accessor in turn
    spelling = parsed.group(1)
    for accessor in ACCESSOR.finditer(parsed.group(2)):
        index, field = accessor.groups()
        spelling += f'[{int(index) - 1}]' if index is not None else f"['{field}']"
    return spelling


def test_the_batch_is_the_plans_31_ok_rows_and_12_random_rows() -> None:
    """The premise every parametrised case below rests on: the plan's batch, all of it on the roster."""
    # The plan's counts, two disjoint lists, and every row a roster row
    assert len(EXPECTED_NAMES) == 31
    assert len(set(RANDOM_ROWS)) == 12
    assert not set(EXPECTED_NAMES) & set(RANDOM_ROWS)
    missing = sorted((set(EXPECTED_NAMES) | set(RANDOM_ROWS)) - set(counterparts()))
    assert not missing, f'not on the roster: {missing}'


def test_the_lexer_reads_comments_and_bindings_as_matlab_does() -> None:
    """The instrument (d) measures with, held to cases whose answer is not in doubt.

    A lexer that called everything bound would make (d) pass on any copy, so
    the refusals matter as much as the finds.
    """
    # A % inside a string survives, a trailing comment does not, and a transpose opens no string
    assert strip_comment("disp('100% done'); % note") == "disp('100% done'); "
    assert strip_comment("y=x'; % transpose") == "y=x'; "
    assert strip_comment("y=x.'*a'; z='%'; % c") == "y=x.'*a'; z='%'; "

    # Every binding form the plan names is found
    assert bound_in('fid=1;', 'fid') == 'assigned'
    assert bound_in('field_prof(m)=2;', 'field_prof') == 'assigned'
    assert bound_in('levels{b}=eig(H);', 'levels') == 'assigned'
    assert bound_in('[vecs,evals_h]=eig(H);', 'evals_h') == 'assigned in a [..]= list'
    assert bound_in("load('data.mat','spectrum');", 'spectrum') == 'loaded'

    # A comparison, a field of another variable, a longer name and a read are not bindings
    assert bound_in('if fid==1, end', 'fid') is None
    assert bound_in('parameters.fid=1;', 'fid') is None
    assert bound_in('fid_off=1;', 'fid') is None
    assert bound_in('plot(fid);', 'fid') is None

    # A signature continued onto a second line yields every parameter, and the spans tile the file
    lines = ['function out=main(a,...', '                  b)', 'out=a+b;', 'end', 'function helper(c)', 'end']
    spans = function_spans(lines)
    assert spans == [FunctionSpan('main', 0, 4, ('a', 'b')), FunctionSpan('helper', 4, 6, ('c',))]


@pytest.mark.parametrize('example', OK_ROWS)
def test_a_both_sides_capture_the_planned_names(example: str) -> None:
    """(a) The `.py` and the copy capture the same names, and they are the plan's."""
    # The names on each side, sorted so that a name captured twice on one side shows
    python_names = sorted(python_capture(example))
    matlab_names = sorted(name for name, _ in matlab_capture(example).pairs)
    expected = sorted(EXPECTED_NAMES[example])

    # The two sides agree with each other, and with the plan
    assert matlab_names == python_names, f'{example}: the .py captures {python_names}, the copy {matlab_names}'
    assert python_names == expected, f'{example}: both sides capture {python_names}, the plan lists {expected}'


@pytest.mark.parametrize('example', OK_ROWS)
def test_b_the_call_closes_the_function_it_belongs_in(example: str) -> None:
    """(b) The copy's call is in the file-named function, or top_q's capture point, before its closing `end`."""
    # The function whose span holds the call, against the one it belongs in
    capture = matlab_capture(example)
    span = holding_span(capture)
    expected = EXPECTED_FUNCTION.get(example, Path(example).stem)
    assert span.name == expected, f'{example}: the call sits in {span.name}, where it belongs in {expected}'

    # The block ends with its blank line, and the next line closes the function
    closing = capture.call_stop + 1
    assert capture.lines[capture.call_stop] == '', f'{example}: no blank line ends the capture block'
    assert closing < span.stop and END.fullmatch(capture.lines[closing]), (
        f'{example}: line {closing + 1} after the block is not the `end` that closes {span.name}'
    )

    # That `end` is the last line of the span that is `end` alone
    later = [index + 1 for index in range(closing + 1, span.stop) if END.fullmatch(capture.lines[index])]
    assert not later, f'{example}: line(s) {later} close {span.name} after the call'


@pytest.mark.parametrize('example', RANDOM_ROWS)
def test_c_a_random_row_has_no_call_no_copy_and_reads_random(example: str) -> None:
    """(c) A row the batch marks RANDOM is instrumented on neither side."""
    # The manifest's status
    assert example in manifest_rows(), f'{example} has no manifest row'
    status = manifest_rows()[example]['status']
    assert status == 'RANDOM', f'{example}: the manifest reads {status}, not RANDOM'

    # No call in the .py, and no copy
    calls = capture_calls(example)
    assert not calls, f'{example}: line(s) {[call.lineno for call in calls]} call spinach_capture'
    copy = COPIES / counterparts()[example]
    assert not copy.exists(), f'{example} has a copy at {copy}'


@pytest.mark.parametrize('example', OK_ROWS)
def test_d_every_captured_matlab_name_is_bound_where_the_call_sits(example: str) -> None:
    """(d) MATLAB can evaluate every expression the copy's call passes, where the call sits."""
    # The call, and the function holding it
    capture = matlab_capture(example)
    span = holding_span(capture)
    assert capture.pairs, f'{example}: the call passes nothing'

    # The function's body, comments stripped, without the capture call itself; the
    # signature is left out because an output named there is not yet bound
    code = '\n'.join(
        strip_comment(line)
        for index, line in enumerate(capture.lines[span.start + 1 : span.stop], start=span.start + 1)
        if not capture.call_start <= index < capture.call_stop
    )

    # Each expression's base name must be a parameter or bound in the function's code
    unbound = []
    for name, expression in capture.pairs:
        base = re.match(r'[A-Za-z]\w*', expression)
        if base is None or not (base.group(0) in span.parameters or bound_in(code, base.group(0))):
            unbound.append(f"'{name}',{expression}")
    assert not unbound, f'{example}: not bound in {span.name}: {", ".join(unbound)}'


@pytest.mark.parametrize('example', OK_ROWS)
def test_e_each_python_value_is_the_matlab_expression_in_python_spelling(example: str) -> None:
    """(e), beyond the plan's four: the same name must hold the same quantity on both sides.

    The comparison joins by name and nothing else, so a Python call that binds
    `answers_2_obs` to `answers[0]['obs']` passes (a) to (d) and compares the
    port's first sweep with MATLAB's second.
    """
    # The names both sides capture; a name on one side only is (a)'s to report
    python_values = python_capture(example)
    shared = [(name, expression) for name, expression in matlab_capture(example).pairs if name in python_values]
    assert shared, f'{example}: no name is captured on both sides'

    # Each Python value, against the MATLAB expression spelled the plan's way
    wrong = [
        f'{name}: MATLAB {expression}, Python {python_values[name]}, expected {python_spelling(expression)}'
        for name, expression in shared
        if python_values[name] != python_spelling(expression)
    ]
    assert not wrong, f'{example}: ' + '; '.join(wrong)
