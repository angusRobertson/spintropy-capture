"""The 26 manifest rows once marked REVIEW: 21 declare what both sides capture, 3 bind a name, 2 say why they cannot.

WHY THIS TEST EXISTS. A REVIEW row gets no capture on either side, so its
example reaches the parity table with no verdict. Each of the 26 was read
against its `.m`, and the two sides often hold one quantity under two names:

  - the `.m` overwrites a state with its projection, `Hz=real(Hz'*traj)`, where
    the port keeps the state in `Hz` and the projection in `Hz_traj`, so the
    generated `spinach_capture(Hz=Hz)` would capture the wrong array and report
    a confident SHAPE_MISMATCH;
  - the `.m` names the spectrum `spec` and the port `spectrum`, and
    `instrument_examples.keys_in_scope` drops a key the Python function does
    not bind, which would drop it from the MATLAB copy too;
  - `[~,D]=eig(...)` leaves a 3x3 matrix in the `.m`'s `D`, where the port's
    `D_eig` is a vector and its `D` is an input.

So the table below pins each name to its Python value as well as to its MATLAB
variable. Three rows show a relaxation superoperator the `.m` never names:
their copies bind it to a name (Validation/corpus/capture_bindings.tsv) from
the very expression the `.m` displays, and the port holds it under that name.
Two rows have nothing a key can reach, and they must stay REVIEW with neither
a call nor a copy, for a reason that is checked in the sources.

WHAT IT READS. The tree of the repository named by the environment variable
B4_TEST_ROOT, by default this one, through test_capture_key_parity.py, whose
static readers of the `.py` and the copy this module loads rather than repeats.
A run pointed at a private tree holding HEAD's files or a mutant is how the
cases are shown to fail. Run this file in a pytest process of its own then.

WHAT MATLAB SAYS. Seven of the rows are also run here, with the hook replaced by
a recorder, and what the Python call passes is held to digits MATLAB printed or
captured under R2025b from a clone of the reference.
Each printed number is recomputed from the captured keys by the `.m`'s own
expression, so the overrides' claim that the shown number follows from the keys
is checked against MATLAB and not against the port's reading of it.

WHAT IT DOES NOT PROVE. That the values of the other fourteen declared rows and of
the three bound rows agree, or that MATLAB evaluates their calls: that is a run of
both sides and scripts/compare_corpus.py.

It is a test of the capture harness, not of the package: it imports a harness
script and reads Validation/.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

#: The sibling test module whose readers this one uses.
SIBLING = Path(__file__).with_name('test_capture_key_parity.py')

# Loaded under a name of its own, since a test module cannot be imported by name under --import-mode=importlib
parity_spec = importlib.util.spec_from_file_location('capture_key_parity_readers', SIBLING)
assert parity_spec is not None and parity_spec.loader is not None
parity = importlib.util.module_from_spec(parity_spec)
sys.modules[parity_spec.name] = parity
parity_spec.loader.exec_module(parity)

#: Each declared row: the name each side captures, and the Python value of that name, as source.
DECLARED: dict[str, dict[str, str]] = {
    'giant_spin/dy_lft_single_1.py': {'D': 'np.diag(D_eig)'},
    'kinetics/frydman_pump_a.py': {'Hz': 'Hz_traj', 'Hx': 'Hx_traj', 'Nz': 'Nz_traj', 'Nx': 'Nx_traj'},
    'kinetics/frydman_pump_b.py': {
        'Hz': 'Hz_traj',
        'Hx': 'Hx_traj',
        'Nz': 'Nz_traj',
        'Nx': 'Nx_traj',
        'COz': 'COz_traj',
        'COx': 'COx_traj',
    },
    'nmr_diffusion/flow_test_3.py': {'traj': 'traj'},
    'nmr_nucleic/expt_data/rna_noesy_expt.py': {'spec_expt': 'spec_expt'},
    'nmr_nucleic/rna_noesy_theo.py': {'spec': 'spec'},
    'nmr_proteins/expt_data/noesy_ubiquitin_expt.py': {'spectrum': 'spectrum'},
    'nqr/pure_nqr_iodine.py': {'spec': 'spec'},
    'nqr/pure_nqr_nitrogen.py': {'spec': 'spec'},
    'optimal_control/mas_powder_control.py': {'fid': 'fid'},
    'singlet_states/carbon_singlet.py': {'R': 'R', 'Sz': 'Sz', 'S': 'S'},
    'singlet_states/decoherence_benzoquinone.py': {'R': 'R'},
    'singlet_states/decoherence_diacetylene.py': {'R': 'R', 'S': 'S'},
    'singlet_states/decoherence_naphthalenetetrone.py': {'R': 'R'},
    'singlet_states/decoherence_urea.py': {'R': 'R', 'Lz': 'Lz', 'S': 'S'},
    'singlet_states/dipolar_singlet.py': {'R': 'R', 'S': 'S'},
    'singlet_states/m2s_example.py': {'rho': 'rho', 'coil': 'coil'},
    'singlet_states/s2m_example.py': {'rho': 'rho', 'coil': 'coil'},
    'singlet_states/warren_singlet.py': {'R': 'R'},
    'spin_chemistry/cidnp_geminate.py': {'Nz': 'Nz', 'rho_reac': 'rho_reac', 'rho_prod': 'rho_prod'},
    'spin_chemistry/cidnp_pumping_1.py': {'R': 'R', 'P': 'P'},
}

#: The rows whose Python binds the .m's name for the capture alone: the name, and the variable it holds.
ALIASED = {
    'nmr_nucleic/rna_noesy_theo.py': ('spec', 'spectrum'),
    'nqr/pure_nqr_iodine.py': ('spec', 'spectrum'),
    'nqr/pure_nqr_nitrogen.py': ('spec', 'spectrum'),
}

#: The rows that stay REVIEW: what in the `.m` keeps a key from reaching the result, as a pattern over its code.
STAYS_REVIEW = {
    'fundamentals/derivative_tests/dirdiff_8_rect.py': r'guess=randn\(2,5\)/3',
    'singlet_states/decoherence_bicyclopropylidene.py': r"^disp\(eigs\(R-speye\(size\(R\)\),20,'SM'\)\+1\);$",
}

#: The rows whose result the `.m` shows and never names: the name each side captures it under, and the `.m`'s line.
BOUND = {
    'relaxation_theory/csa_csa_xcorr_1.py': ('R', 'disp(full(relaxation(spin_system)));'),
    'relaxation_theory/dd_csa_xcorr_1.py': ('R', 'disp(full(relaxation(spin_system)));'),
    'relaxation_theory/dd_relaxation_2.py': ('R_sup', 'disp(full(relaxation(spin_system)));'),
}

#: The expression every one of those copies binds: the one the `.m` displays, inside its `disp(full(...))`.
BOUND_EXPRESSION = 'relaxation(spin_system)'

#: A row that may leave REVIEW with still no key: one line in the hand-kept list of random examples makes this RANDOM.
NO_KEY_STATUSES = {'fundamentals/derivative_tests/dirdiff_8_rect.py': ('REVIEW', 'RANDOM')}

#: The Gaussian log decoherence_bicyclopropylidene reads, whose protons are its spins.
BICYCLOPROPYLIDENE_LOG = 'src/spintropy/demodata/gaussian/standard_systems/bicyclopropylidene.log'


def file_named_function(example: str) -> ast.FunctionDef:
    """The top-level `def` named after the example's file, which is where its capture call belongs."""
    # Every top-level def of that name; the roster's rows each have exactly one
    tree = ast.parse((parity.EXAMPLES / example).read_text())
    named = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == Path(example).stem]
    assert len(named) == 1, f'{example}: {len(named)} top-level functions are named after the file'
    return named[0]


def matlab_source(example: str) -> str:
    """The pristine `.m` of the example, with the comments of each line stripped."""
    # The reference tree the generator renders from
    path = parity.ie.REFERENCE / parity.counterparts()[example]
    return '\n'.join(parity.strip_comment(line).rstrip() for line in path.read_text(errors='replace').splitlines())


def test_the_tables_cover_the_26_rows_and_nothing_twice() -> None:
    """Twenty-one declared, three bound and two kept, none twice: a row dropped from a table would go unchecked."""
    assert len(DECLARED) == 21
    assert len(BOUND) == 3
    assert len(STAYS_REVIEW) == 2
    assert len(set(DECLARED) | set(BOUND) | set(STAYS_REVIEW)) == 26


@pytest.mark.parametrize('example', sorted(BOUND))
def test_a_bound_row_declares_its_one_key_and_binds_what_the_m_displays(example: str) -> None:
    """The manifest reads OK with the bound name, and the binding is the expression inside the `.m`'s own `disp`."""
    name, shown = BOUND[example]
    row = parity.manifest_rows()[example]
    assert (row['status'], row['basis'], row['keys']) == ('OK', 'override', name), (
        f'{example}: the manifest reads {row}'
    )
    assert parity.ie.capture_bindings().get(example) == [(name, BOUND_EXPRESSION)]

    # The `.m` still shows that expression and still gives it no name
    code = matlab_source(example)
    assert shown in code.splitlines(), f'{example}: the .m no longer reads {shown}'
    assert f'full({BOUND_EXPRESSION})' in shown
    assert not parity.bound_in(code, name), f'{example}: the .m now assigns {name} itself'


@pytest.mark.parametrize('example', sorted(BOUND))
def test_a_bound_rows_copy_is_the_pristine_m_plus_the_two_blocks(example: str) -> None:
    """The tracked copy is what the generator writes, and the lines of the `.m` are in it unchanged."""
    name, _ = BOUND[example]
    copy = (parity.COPIES / parity.counterparts()[example]).read_text()
    pristine = (parity.ie.REFERENCE / parity.counterparts()[example]).read_text(errors='replace')
    assert copy == parity.ie.render_matlab(pristine, [name], None, [(name, BOUND_EXPRESSION)])
    was_source, was_call = parity.ie.split_block(copy)
    assert was_source == parity.ie.posix_paths(pristine).splitlines()
    assert was_call == [f"spinach_capture('{name}',{name});"]
    assert parity.ie.binding_lines(copy) == [f'{name}={BOUND_EXPRESSION};']


@pytest.mark.parametrize('example', sorted(BOUND))
def test_a_bound_rows_python_call_captures_the_superoperator_it_printed(example: str) -> None:
    """The port binds the name to `relaxation(spin_system)` and its one capture call passes that variable."""
    name, _ = BOUND[example]
    function = file_named_function(example)
    assigned = [
        ast.unparse(node.value)
        for node in ast.walk(function)
        if isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == [name]
    ]
    assert assigned == [BOUND_EXPRESSION], f'{example}: {name} is assigned {assigned}'
    calls = parity.capture_calls(example)
    assert len(calls) == 1 and [(keyword.arg, ast.unparse(keyword.value)) for keyword in calls[0].keywords] == [
        (name, name)
    ]


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_manifest_reads_ok_with_the_keys_declared(example: str) -> None:
    """The row is an override of status OK, with the names in the order the two calls pass them."""
    row = parity.manifest_rows()[example]
    assert row['status'] == 'OK', f'{example}: the manifest reads {row["status"]}'
    assert row['basis'] == 'override', f'{example}: the keys came from {row["basis"]}, not the override table'
    assert row['keys'].split(',') == list(DECLARED[example]), f'{example}: the manifest declares {row["keys"]}'


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_generator_keeps_every_key_on_both_sides(example: str) -> None:
    """`keys_in_scope` reads the Python to decide what the copy captures, so a key it drops is lost on both sides."""
    keys, dropped = parity.ie.keys_for(example, parity.manifest_rows()[example])
    assert keys == list(DECLARED[example])
    assert dropped == [], f'{example}: not bound in the Python function: {dropped}'


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_python_call_binds_each_name_to_what_the_example_shows(example: str) -> None:
    """One call, with the declared names and the declared values: `Hz=Hz` in frydman_pump_a captures the state."""
    assert parity.python_capture(example) == DECLARED[example]
    assert len(parity.capture_calls(example)) == 1, f'{example}: more than one capture call'


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_python_call_is_the_last_thing_its_function_does(example: str) -> None:
    """The call closes the file-named function, where every key is bound and nothing can return before it."""
    last = file_named_function(example).body[-1]
    assert isinstance(last, ast.Expr) and isinstance(last.value, ast.Call), f'{example}: the function ends otherwise'
    assert getattr(last.value.func, 'id', None) == 'spinach_capture', f'{example}: its last statement is another call'


@pytest.mark.parametrize('example', sorted(ALIASED))
def test_an_alias_holds_the_plotted_array_and_only_the_capture_reads_it(example: str) -> None:
    """`spec = spectrum` sits directly above the call, and no line before it uses the name."""
    name, plotted = ALIASED[example]
    function = file_named_function(example)

    # The statement before the call is the alias
    alias = function.body[-2]
    assert isinstance(alias, ast.Assign), f'{example}: the statement before the call is not an assignment'
    assert [target.id for target in alias.targets if isinstance(target, ast.Name)] == [name]
    assert isinstance(alias.value, ast.Name) and alias.value.id == plotted

    # Nothing earlier in the function reads or writes the name, so the physics cannot depend on it
    for statement in function.body[:-2]:
        names = {node.id for node in ast.walk(statement) if isinstance(node, ast.Name)}
        assert name not in names, f'{example}: line {statement.lineno} uses {name}'


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_copy_is_what_the_generator_writes_from_the_manifest(example: str) -> None:
    """The tracked copy is the pristine `.m` plus the block, in the default function, byte for byte."""
    copy = parity.COPIES / parity.counterparts()[example]
    pristine = (parity.ie.REFERENCE / parity.counterparts()[example]).read_text(errors='replace')
    assert parity.ie.capture_point(example).matlab_function is None, f'{example} has a capture point'
    assert copy.read_text() == parity.ie.render_matlab(pristine, list(DECLARED[example]), None)


@pytest.mark.parametrize('example', sorted(DECLARED))
def test_the_copy_captures_each_name_from_the_variable_of_that_name(example: str) -> None:
    """The MATLAB call passes the same names, in the file-named function, each from a variable bound there."""
    capture = parity.matlab_capture(example)
    assert capture.pairs == [(name, name) for name in DECLARED[example]]

    # The call sits in the function named after the file
    span = parity.holding_span(capture)
    assert span.name == Path(example).stem, f'{example}: the call sits in {span.name}'

    # Each variable is bound in that function, outside the call itself
    code = '\n'.join(
        parity.strip_comment(line)
        for index, line in enumerate(capture.lines[span.start + 1 : span.stop], start=span.start + 1)
        if not capture.call_start <= index < capture.call_stop
    )
    unbound = [name for name in DECLARED[example] if not parity.bound_in(code, name)]
    assert not unbound, f'{example}: not bound in {span.name}: {unbound}'


@pytest.mark.parametrize('example', sorted(STAYS_REVIEW))
def test_a_row_with_nothing_comparable_has_no_key_no_call_and_no_copy(example: str) -> None:
    """A Python call under a row MATLAB never runs leaves one language capturing, which no comparison can read."""
    row = parity.manifest_rows()[example]
    assert row['status'] in NO_KEY_STATUSES.get(example, ('REVIEW',)), f'{example}: the manifest reads {row}'
    assert row['keys'] == '-', f'{example}: the manifest declares {row["keys"]}'
    calls = parity.capture_calls(example)
    assert not calls, f'{example}: line(s) {[call.lineno for call in calls]} call spinach_capture'
    assert not (parity.COPIES / parity.counterparts()[example]).exists(), f'{example} has a copy'


@pytest.mark.parametrize('example', sorted(STAYS_REVIEW))
def test_the_reason_a_row_stays_review_still_stands_in_its_m(example: str) -> None:
    """Should upstream name the result, this fails, and the row can then declare a key."""
    code = matlab_source(example)
    assert re.search(STAYS_REVIEW[example], code, re.MULTILINE), f'{example}: {STAYS_REVIEW[example]} is gone'


def test_bicyclopropylidenes_superoperator_is_too_large_to_densify() -> None:
    """Eight protons make 4**8 Liouville states, so the hook's dense R is at least 34 GB on each side."""
    # The formula of the molecule, of which the example keeps the protons as 1H and no other atom
    log = (parity.TEST_ROOT / BICYCLOPROPYLIDENE_LOG).read_text(errors='replace')
    formula = re.search(r'Stoichiometry\s+(\S+)', log)
    assert formula is not None and formula.group(1) == 'C6H8'

    # The dense array of doubles the capture hook would write
    dimension = 4**8
    assert dimension == 65536
    assert dimension**2 * 8 > 34e9


@pytest.fixture
def recorded_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[str], dict[str, np.ndarray]]:
    """Runs an example with the hook replaced by a recorder, and returns what its one call passed, densified."""
    # Figures go nowhere, and anything an example writes goes into this test's scratch
    monkeypatch.setenv('MPLBACKEND', 'Agg')
    monkeypatch.chdir(tmp_path)

    def run(example: str) -> dict[str, np.ndarray]:
        # The example's own name for the hook, absent on a module that does not call it
        module = importlib.import_module('spintropy.examples.' + example.replace('/', '.'))
        calls: list[dict[str, object]] = []
        monkeypatch.setattr(module, 'spinach_capture', lambda **keys: calls.append(keys), raising=False)
        getattr(module, Path(example).name)()
        assert len(calls) == 1, f'{example}: {len(calls)} capture calls'

        # Dense, as both hooks write them
        return {name: value.toarray() if sps.issparse(value) else np.asarray(value) for name, value in calls[0].items()}

    return run


def test_m2s_keys_give_the_number_matlab_printed(recorded_call: Callable[[str], dict[str, np.ndarray]]) -> None:
    """The `.m` prints num2str(coil'*rho), which MATLAB wrote as -0.24075+3.8164e-17i."""
    keys = recorded_call('singlet_states/m2s_example')
    assert (keys['coil'].conj().T @ keys['rho']).item().real == pytest.approx(-0.24075, abs=6e-6)


def test_pumping_keys_give_the_matrix_matlab_printed(recorded_call: Callable[[str], dict[str, np.ndarray]]) -> None:
    """The `.m` shows P'*R*P after both magpump calls, so an R taken before either misses the 1.3 or the 34.0."""
    keys = recorded_call('spin_chemistry/cidnp_pumping_1')

    # MATLAB's four decimals, in the order of P=[U Hz Fz -HzFz]
    printed = np.array(
        [
            [0, 0, 0, 0],
            [1.3000, -0.1294, -0.0474, 0],
            [34.0001, -0.0474, -1.6784, -0.1315],
            [0, 0, -0.1315, -1.6410],
        ]
    )
    projected = keys['P'].conj().T @ keys['R'] @ keys['P']
    assert np.max(np.abs(projected - printed)) < 6e-5


def test_dy_lft_key_is_the_eigenvalue_matrix_matlab_printed(
    recorded_call: Callable[[str], dict[str, np.ndarray]],
) -> None:
    """`[~,D]=eig(...)` leaves a 3x3 in the `.m`'s D, and diag(D) printed unsorted as 19.3084, 0.0521629, 0.0376648."""
    captured = recorded_call('giant_spin/dy_lft_single_1')['D']
    assert captured.shape == (3, 3)
    assert np.real(np.diag(captured)) == pytest.approx([19.3084, 0.0521629, 0.0376648], rel=1e-5)
    assert np.count_nonzero(captured - np.diag(np.diag(captured))) == 0


def test_geminate_keys_give_the_numbers_matlab_printed(recorded_call: Callable[[str], dict[str, np.ndarray]]) -> None:
    """The `.m` prints real(Nz'*rho_reac) and real(Nz'*rho_prod), which MATLAB wrote as -9.827e-06 and 9.827e-06."""
    keys = recorded_call('spin_chemistry/cidnp_geminate')
    reactants = (keys['Nz'].conj().T @ keys['rho_reac'].reshape(-1, 1)).item().real
    products = (keys['Nz'].conj().T @ keys['rho_prod'].reshape(-1, 1)).item().real
    assert reactants == pytest.approx(-9.827e-06, rel=1e-3)
    assert products == pytest.approx(9.827e-06, rel=1e-3)


def test_frydman_keys_are_the_projections_matlab_captured(
    recorded_call: Callable[[str], dict[str, np.ndarray]],
) -> None:
    """MATLAB's captured Hz, Hx, Nz and Nx at the first, fiftieth and last of 100 points: a state vector has no such."""
    keys = recorded_call('kinetics/frydman_pump_a')

    # Far larger than the 5.3e-15 the run graded, and far smaller than the 1e-5 scale of the curves
    matlab_points = {
        'Hz': [1.04452592217566e-17, 1.8747103261474375e-06, 3.6622166794232496e-06],
        'Hx': [2.0056829685818047e-05, 1.237717621870627e-05, 7.411762670454207e-06],
        'Nz': [-4.0586797642712016e-19, 1.7115170064627168e-06, 3.6147342505743076e-06],
        'Nx': [-1.6639341882567892e-18, 8.79685883964978e-06, 1.3704010235691136e-05],
    }
    for name, points in matlab_points.items():
        curve = keys[name].ravel()
        assert curve.size == 100, f'{name} holds {curve.size} points'
        assert curve[[0, 49, 99]] == pytest.approx(points, abs=1e-12), name


def test_nqr_alias_holds_the_spectrum_matlab_captured(recorded_call: Callable[[str], dict[str, np.ndarray]]) -> None:
    """MATLAB's spec at its largest element, the 429th of 512, which the fid or an unshifted spectrum does not hold."""
    captured = recorded_call('nqr/pure_nqr_iodine')['spec']
    assert captured.shape == (512,)
    assert captured[428] == pytest.approx(0.00012552009297998575, rel=1e-8)


def test_ubiquitin_key_keeps_matlabs_orientation(recorded_call: Callable[[str], dict[str, np.ndarray]]) -> None:
    """MATLAB's spectrum is 1024x2048 with 187984 at row 101, column 201: a transposed read fails, a squeeze cannot."""
    captured = recorded_call('nmr_proteins/expt_data/noesy_ubiquitin_expt')['spectrum']
    assert captured.shape == (1024, 2048)
    assert captured[100, 200] == 187984
    assert float(captured.sum(dtype=np.float64)) == 33804378123.0
