"""
run_example.py - Runner script for Spintropy example files.

Executes an example file with non-interactive matplotlib backend,
saves any generated plots as PNG files, and captures stdout.

Usage:
    python run_example.py <example_file.py> [--plots-dir <dir>] [--capture-dir <dir>] [--workdir <dir>]

The script:
  1. Sets MPLBACKEND=Agg (non-interactive)
  2. Monkey-patches plt.show() to save figures as PNGs, and saves the figures
     still open when the example ends, as <capture key>_fig<NNN>.png, after
     deleting the figures an earlier run of the example left under that key
  3. With --workdir, moves into that directory, which must be empty
  4. Runs the example's main function
  5. With --workdir, prints `WORKDIR_LEFT <path>` for each file the example
     left there
  6. Prints `BACKEND_AT_EXIT <name>`, the array backend the example ended
     under (`-` when it never loaded one), so that a GPU runner can tell a
     device run from a CPU fallback whatever the spin system's output setting
  7. Prints `COMPUTE_S <seconds>` on the last line of stdout
  8. Returns exit code 0 on success, 1 on error

--workdir runs the example in a working directory of its own, so that a file
it saves by a bare name lands there rather than wherever the caller stood --
for a batch job, the repository root. Every path given on the command line is
resolved against the CALLER's working directory first, so a relative
--plots-dir or --capture-dir means the same with the flag as without it. The
directory must be empty: a stale one could hand the example files it did not
make. Without the flag the working directory is not touched.

A figure's name starts with the example's capture key: its path under
src/spintropy/examples with '/' replaced by '__' and no extension, the key its
parity capture is saved under, so that two examples of one file name in
different folders never share a figure's name. A file outside the corpus has
no key, and its figures are named by its file name, which stderr notes.
Before the example runs, the figures an earlier run left under the same name
(<name>_fig<NNN>.png in the folder its figures go to) are deleted, and
nothing else is.

COMPUTE_S is the example BODY alone -- interpreter start-up and this
script's own imports are outside it. The batch runner records process wall
time as well, and both columns are kept, because the two answer different
questions and the gap between them is not small: MATLAB's start-up and
run_spinach take more than ten seconds where Python reaches this point in
under one. Comparing process wall alone would report a large speed-up on a
one-second example that is entirely about interpreter start-up.
"""

import sys
import os
import time
import traceback

# One BLAS thread unless the runner set its own, before numpy loads (matplotlib
# pulls it in), since a BLAS library reads its thread count once, when it loads.
# parfor() pins its own workers; this covers the arithmetic outside any pool
for _threads_var in (
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
):
    os.environ.setdefault(_threads_var, '1')

# Force non-interactive backend before any matplotlib import
os.environ['MPLBACKEND'] = 'Agg'

import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _resolve_plots_dir(plots_dir, example_name):
    """Route multi-output examples to dedicated subfolders."""
    for prefix in ('slosh_test_', 'diffusion_test_', 'flow_test_'):
        if example_name.startswith(prefix):
            # e.g. slosh_test_1 → slosh_test/, diffusion_test_2a → diffusion_test/
            return os.path.join(plots_dir, prefix.rstrip('_'))
    return plots_dir


def remove_older_figures(figures_dir, example_name):
    """Delete the figures an earlier run of this example left in its folder, and nothing else.

    Those are the files named <example_name>_fig<NNN>.png, as this runner
    names them; a file of any other name, another example's included, stays,
    and so does a directory.
    """
    older_figure = re.compile(re.escape(example_name) + r'_fig[0-9]+\.png')
    for entry in sorted(os.listdir(figures_dir)):
        if older_figure.fullmatch(entry) and os.path.isfile(os.path.join(figures_dir, entry)):
            os.remove(os.path.join(figures_dir, entry))


def patch_plt_show(plots_dir, example_name, example_stem):
    """Replace plt.show() with a function that saves all open figures.

    The figures are named by example_name and routed to a subfolder by
    example_stem, the example's file name without its folder. Returns the
    original plt.show and the function that saves every open figure, which
    the runner calls once more when the example has ended.
    """
    counter = [0]

    # Route the multi-output examples to their subfolders
    resolved_dir = _resolve_plots_dir(plots_dir, example_stem)
    os.makedirs(resolved_dir, exist_ok=True)

    # An earlier run's figures of this example go before this run saves any
    remove_older_figures(resolved_dir, example_name)

    original_show = plt.show

    def save_open_figures():
        # One number runs through the whole example, in the order its figures were saved
        figs = [plt.figure(n) for n in plt.get_fignums()]
        for fig in figs:
            counter[0] += 1
            fname = os.path.join(resolved_dir, f'{example_name}_fig{counter[0]:03d}.png')
            # Written under another name and renamed, so a run killed mid-save
            # leaves no truncated figure. Closed whether or not it could be
            # written, so each figure is tried once and keeps its number
            try:
                fig.savefig(fname + '.part', format='png', dpi=150, bbox_inches='tight')
                os.replace(fname + '.part', fname)
            finally:
                plt.close(fig)
                if os.path.exists(fname + '.part'):
                    os.remove(fname + '.part')

    def saving_show(*args, **kwargs):
        # plt.pause() internally calls plt.show(block=False) — skip those
        # to avoid saving incomplete animation frames and closing figures
        # that the animation loop is still using
        if kwargs.get('block') is False or (args and args[0] is False):
            return
        save_open_figures()

    plt.show = saving_show
    return original_show, save_open_figures


def run_example(example_path, plots_dir):
    """Run a single example file and save its plots.

    Returns (exit_code, compute_seconds). The clock starts at the exec of the
    example body, so it excludes interpreter start-up and this script's
    imports but includes the example's own lazy `from spintropy import ...`
    resolution -- which is the example's cost to bear, and is the same
    boundary MATLAB's run() sits at once run_spinach has set the path.
    """

    # The figures carry the example's capture key; a file outside the corpus has none, and they carry its file name
    example_stem = os.path.splitext(os.path.basename(example_path))[0]
    example_name = capture_key(example_path)
    if example_name is None:
        example_name = example_stem
        print(
            f'note: {example_path} is not under {examples_root()}, so it has no capture key, '
            f'and its figures are named by its file name, {example_stem}',
            file=sys.stderr,
        )

    # Ensure plots directory exists
    os.makedirs(plots_dir, exist_ok=True)

    # Patch plt.show
    original_show, save_open_figures = patch_plt_show(plots_dir, example_name, example_stem)

    # Set before the try so the finally can always report a number: a failure
    # that never reached the exec must not be timed as if it had run.
    started = None
    elapsed = [0.0]

    try:
        # Read and execute the file with __name__ set to '__main__'
        example_abs = os.path.abspath(example_path)
        with open(example_abs, 'r') as f:
            code = f.read()

        # Build a namespace that mimics running the file as __main__
        ns = {'__name__': '__main__', '__file__': example_abs, '__builtins__': __builtins__}

        # Add the file's directory to sys.path so relative imports work
        file_dir = os.path.dirname(example_abs)
        if file_dir not in sys.path:
            sys.path.insert(0, file_dir)

        started = time.perf_counter()
        exec(compile(code, example_abs, 'exec'), ns)
        return 0, elapsed

    except SystemExit as e:
        # Some scripts call sys.exit()
        return (e.code if e.code is not None else 0), elapsed

    except Exception:
        traceback.print_exc()
        return 1, elapsed

    finally:
        if started is not None:
            elapsed[0] = time.perf_counter() - started
        # Restore original plt.show
        plt.show = original_show
        # Save the figures still open, as run_example.m does, failed or not: a partial figure shows where
        # the example got to. A figure that cannot be written is reported and the rest still saved; each
        # pass closes at least the one it failed on, so there are no more passes than figures
        for _ in range(len(plt.get_fignums())):
            try:
                save_open_figures()
            except Exception as figure_error:
                print(f'could not save a figure of {example_name}: {figure_error!r}', file=sys.stderr)
        # Close any remaining figures
        plt.close('all')


def examples_root():
    """The corpus's root, src/spintropy/examples, as an absolute path."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'spintropy', 'examples')
    return os.path.abspath(root)


def capture_key(example_path):
    """The example's capture key, or None for a file outside the corpus.

    The key is the roster path with '/' replaced by '__' and no extension,
    because that is the join key compare_corpus.py reconstructs by reversing
    the substitution. The parity capture and the figures are both named by it.
    """
    example_abs = os.path.abspath(example_path)
    root = examples_root()
    if not example_abs.startswith(root + os.sep):
        return None
    rel = os.path.relpath(example_abs, root)
    flat = rel.replace(os.sep, '__')
    return os.path.splitext(flat)[0]


def capture_destination(example_path, capture_dir):
    """Where this example's parity capture goes, or None.

    The name is the capture key. Deriving it here rather than letting the
    caller pass a filename is what stops the two sides from ever disagreeing
    about the name of the same example.
    """
    if not capture_dir:
        return None
    key = capture_key(example_path)
    if key is None:
        # An example outside the corpus has no roster path, so it has no join
        # key and nothing to compare against. Refused rather than guessed.
        raise SystemExit(
            f'--capture-dir needs an example under {examples_root()}, but got {os.path.abspath(example_path)}. '
            f'A file outside the corpus has no roster path to key the comparison on.'
        )
    return os.path.join(capture_dir, key + '.npz')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(
            'Usage: python run_example.py <example_file.py> [--plots-dir <dir>] [--capture-dir <dir>] [--workdir <dir>]'
        )
        sys.exit(1)

    # Every path the caller named, made absolute against the CALLER's working
    # directory before --workdir can move this process out of it.
    example_path = os.path.abspath(sys.argv[1])
    plots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Validation', 'python-plots')

    if '--plots-dir' in sys.argv:
        idx = sys.argv.index('--plots-dir')
        plots_dir = sys.argv[idx + 1]
    plots_dir = os.path.abspath(plots_dir)

    # Set BEFORE the example runs: spinach_capture() reads the variable at call
    # time and no-ops when it is unset, so an example instrumented but run
    # without this flag behaves as an uninstrumented one
    if '--capture-dir' in sys.argv:
        idx = sys.argv.index('--capture-dir')
        os.environ['SPINTROPY_CAPTURE'] = capture_destination(example_path, os.path.abspath(sys.argv[idx + 1]))

    # The example's own working directory, which must start empty.
    workdir: str | None = None
    if '--workdir' in sys.argv:
        idx = sys.argv.index('--workdir')
        workdir = os.path.abspath(sys.argv[idx + 1])
        os.makedirs(workdir, exist_ok=True)
        if os.listdir(workdir):
            raise SystemExit(
                f'--workdir {workdir} is not empty. A stale directory could hand the example files it did not '
                f'make; name an empty or a new one.'
            )
        os.chdir(workdir)

    exit_code, compute_s = run_example(example_path, plots_dir)

    # What the example left in its working directory, one line per file, so
    # that a batch runner can report it before the directory is removed.
    if workdir is not None:
        for dirpath, dirnames, filenames in os.walk(workdir):
            dirnames.sort()
            for filename in sorted(filenames):
                print(f'WORKDIR_LEFT {os.path.relpath(os.path.join(dirpath, filename), workdir)}')

    # The array backend the example ended under, read from this process, so
    # that a GPU run is told from a CPU fallback whatever the spin system's
    # output setting; '-' when the example never loaded the backend
    backend_module = sys.modules.get('spintropy.kernel.backend')
    print(f'BACKEND_AT_EXIT {backend_module.get_backend().name if backend_module is not None else "-"}')

    # Last line of stdout, in a fixed shape, so the batch runner can pick it
    # out of whatever the example printed. Emitted on failure too: a run that
    # died after 400 s is a different thing from one that died on line one.
    print(f'COMPUTE_S {compute_s[0]:.3f}')
    sys.exit(exit_code)
