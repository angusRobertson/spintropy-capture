# spintropy-capture

The harness that ran MATLAB Spinach and Spintropy, its Python translation, side
by side on every example of Spinach's example corpus, captured the results each
example declares, and compared the two. It is published so that the comparison
can be rerun, checked, or adapted to another cluster.

> **PLACEHOLDER: the paper.** The citation of the paper that reports this
> comparison is added here when the paper is published.
>
> **PLACEHOLDER: the captures.** The arrays the published run captured are in a
> Zenodo record, linked here when it is deposited: `ZENODO_VERSION_DOI`.

## What the harness does

1. **Every example exists twice**: the MATLAB original in Spinach's `examples/`,
   and its translation under the package's `src/spintropy/examples/`. Each
   carries one capture call, which records the arrays the example declares as
   its result, under the same names in both languages.
   `Validation/corpus/capture_keys.tsv` is the manifest of those names. The
   Python calls are part of the package's examples; the MATLAB copies, each
   Spinach example with its call added, are in `Validation/matlab-examples/`.
2. **The one-off sweep**, `scripts/oneoff_sweep.py`, runs each side of each
   example as a SLURM array task in an allocation of its own, sized to its
   memory and capped in time. Each run is measured from its own job step: wall
   time, the time of the example body alone (`COMPUTE_S`), CPU time and peak
   memory. A relay job merges what has finished and submits what is still owed,
   until nothing is.
3. **The runtime builders** write each side's measurements into
   `Validation/spintropy_runtimes.tsv` and `Validation/matlab_runtimes.tsv`.
4. **The comparison**, `scripts/compare_corpus.py`, joins the two sets of
   captures and the two runtime tables into `Validation/parity_comparison.tsv`.
   Each captured array is scored by its scale-relative difference,
   max|py − ml| / max(max|py|, max|ml|), or by the absolute difference where
   both sides are below 1e-12 and so are rounding error. The worst array grades
   the example IDENTICAL (exact), TIGHT (≤ 1e-12), CLOSE (≤ 1e-6), LOOSE
   (≤ 1e-3) or DIFFER, with the speed-up and the memory ratio of the two sides
   beside it.
5. **The physics tests**: `scripts/run_test_parity.sh` runs Spinach's own
   analytic test suite under MATLAB, and its translation (the package's
   `src/spintropy/tests/`) under pytest. It records each check's distance from
   its analytic reference on both sides and joins the two into
   `Validation/test_parity.tsv`.

The tables of the published run ship here as that run left them.

## What is here

| path | what it is |
|---|---|
| `scripts/oneoff_sweep.py`, `scripts/lib/oneoff_sizing.py`, `scripts/lib/runtime_tiers.py` | the sweep, its sizing rule and its runtime tiers |
| `scripts/submit/slurm/` | `submit.sh`, the wrapper every job goes through; `oneoff.sbatch`, one side of one example; `job.sbatch`, any one command in a job |
| `scripts/run_example.py`, `scripts/matlab_benchmarks/run_example.m` | the two example runners |
| `scripts/matlab_benchmarks/` | `spinach_capture.m`, the MATLAB capture hook; `spinach_fix_path.m`, Spinach's path set-up, with its release shim (`r2025b_shim/`); the pool-timing shim (`pool_timing_shim/`); `run_test_parity.m`, the physics-test driver |
| `scripts/run_capped.py`, `scripts/scope_exec.sh`, `scripts/lib/runner_guards.sh`, `scripts/lib/oneoff_job.sh` | one example in one job step: its caps, its measurements and its verdict |
| `scripts/instrument_examples.py`, `scripts/capture_keys.py`, `scripts/capture_batches.py`, `scripts/lib/corpus.py` | the capture calls, the manifest of what each example declares, and the reader of the roster |
| `scripts/compare_corpus.py`, `scripts/compare_captures.py`, `scripts/example_runtimes.py`, `scripts/matlab_runtimes.py` | the comparison and the runtime tables |
| `scripts/compare_figures.py` | the figures both sides saved, side by side |
| `scripts/run_test_parity.sh`, `scripts/compare_tests.py`, `scripts/lib/mirror_guard.sh` | the physics-test comparison |
| `scripts/sync_reference.py` | rebuilds the MATLAB reference |
| `scripts/make_zenodo_tree.py`, `scripts/zenodo/cc-by-4.0-legalcode.txt` | the builder of the published run's Zenodo record, which also checks a downloaded one, and the record's licence, Creative Commons' legal code as published |
| `scripts/lib/host_profile.sh`, `scripts/hosts/cosmos.sh`, `scripts/hosts/workstation.sh`, `scripts/host.conf.example` | the host layer: the HPC profile of the one site it was run on, as the worked example, and the workstation profile |
| `tests/` | the harness's own tests |
| `Validation/corpus/roster.txt`, `Validation/corpus/tiers.txt`, `Validation/corpus/infeasible.txt` | the corpus: each example and its MATLAB counterpart, the declared runtime tiers, and the examples no run finishes, each with its reason |
| `Validation/corpus/capture_keys.tsv`, `Validation/corpus/capture_keys.overrides.tsv`, `Validation/corpus/capture_points.tsv`, `Validation/corpus/capture_bindings.tsv` | the capture manifest, the keys declared by hand, where the capture call goes when not at the end, and the results a MATLAB copy binds to a name where the MATLAB example gives them none |
| `Validation/corpus/fit_comparables.tsv`, `Validation/corpus/nondeterministic_examples.txt`, `Validation/corpus/unreproducible_optimisations.txt`, `Validation/corpus/partly_nondeterministic_examples.txt`, `Validation/corpus/memory_probe.tsv` | the fits compared on their residual, the examples that draw random numbers, the examples whose optimisation is not reproducible, the compared examples with an unreproducible figure, and the peak memory of a Python row that has no measured one |
| `Validation/corpus/reformatted_sources.tsv` | the examples whose text was rewritten after the published run captured them, each with its source's hash at the capture and now, and what differs (the module docstring; for two, a citation decorator as well) |
| `Validation/corpus/reference_fixes.tsv`, `Validation/upstream_baseline.txt` | the manifest of the overlay, and the reference commit the instrumenter checks its copies against |
| `Validation/matlab-examples/` | Spinach's examples, each with its capture call: what the MATLAB side ran |
| `Validation/spinach-overlay/` | the Spinach files in which the reference differs from upstream's pinned commit |
| `Validation/spintropy_runtimes.tsv`, `Validation/matlab_runtimes.tsv` | the runtimes of the published run, which `plan` also sizes a sweep from |
| `Validation/parity_comparison.tsv`, `Validation/parity_comparison.built`, `Validation/test_parity.tsv` | the comparison of the published run and the date it was built, and its physics-test comparison |
| `LICENSE`, `LICENSE.spinach` | the licence, and MATLAB Spinach's notice for the Spinach files here |

## What is not here, and why

- **MATLAB Spinach.** It is Ilya Kuprov's, published under the MIT licence at
  <https://github.com/IlyaKuprov/Spinach>. The capture ran one commit of that
  repository, the pin, with 35 files changed or added: six of upstream's later
  fixes of its own bugs, and one change of the capture's own that adapts two of
  upstream's test files to that tree. Those files ship in
  `Validation/spinach-overlay/`. `scripts/sync_reference.py` clones upstream at
  the pin, writes the overlay over the clone, and checks that the result is the
  tree the capture ran, by its git tree id. It switches off, in the clone,
  every git setting that changes a file as it is checked out, line-ending
  conversion among them, and checks every file on disk against the commit it
  makes, byte for byte. A reader's reference is then the published run's, file
  for file.
- **Spintropy.** The package is a repository of its own,
  <https://github.com/angusRobertson/spintropy>. Installing it from PyPI never
  needs this harness. This harness needs a git checkout of the package, because
  it runs the examples and the physics tests from the package's source tree,
  and checks that tree for changes while a sweep runs.
- **The captures.** The arrays each side returned are not kept in git, being
  too large for it. The published run's are in the Zenodo record linked at the
  top.
- **MATLAB, its Parallel Computing Toolbox, and a cluster.**

## The published run's files

The arrays, figures and terminal output of the published run are in its Zenodo
record, linked at the top: five archives, beside a `README.md`, a `LICENSE`
(Creative Commons Attribution 4.0), a `MANIFEST.tsv` that lists every member
with its sha256, and the files `MD5SUMS` and `SHA256SUMS`. Every member keeps
the path it has here, so each archive, unzipped at the root of this clone,

```bash
unzip -n cpu_python_captures.zip
```

puts its files where `scripts/compare_corpus.py`, `scripts/compare_figures.py`
and `scripts/compare_captures.py` read them, and `-n` never replaces a file the
clone already holds. Check a download first with `md5sum -c MD5SUMS` and
`sha256sum -c SHA256SUMS` in its folder, or with

```bash
.venv/bin/python scripts/make_zenodo_tree.py --verify <folder>
```

which also checks every member of every archive against `MANIFEST.tsv`. In the
text files, the absolute path of the repository the run used is written
`<REPOSITORY>`: the one rule the record's README states, and the only change
from what the run left. A clone that has run the corpus itself builds a record
of its own run with `.venv/bin/python scripts/make_zenodo_tree.py`, into
`Zenodo/`, in a job where there is a scheduler. A record is never rebuilt from
its own archives: unzipped, their text holds `<REPOSITORY>` already, and the
builder refuses a text file that does.

## Requirements

- **A SLURM cluster or a workstation.** The harness has two configurations.
  On an HPC cluster, the sweep submits job arrays and measures each example in
  a job step of its own, and the runners refuse to start outside one of the
  harness's own jobs on a host whose profile names SLURM. A workstation, one
  box with no scheduler, runs everything but the sweep
  ([On a workstation](#on-a-workstation)).
- **MATLAB with the Parallel Computing Toolbox.** Spinach at the pin asks for
  R2026a. R2025b runs it through the release shim in
  `scripts/matlab_benchmarks/r2025b_shim/`, which
  `scripts/matlab_benchmarks/spinach_fix_path.m` applies when Spinach refuses
  that release, and which leaves Spinach's own files as they are. The published
  run used R2025b with the shim.
- **A display for MATLAB's figures.** A compute node has none, and R2025b
  aborts at the first figure it draws without one. The worked profile starts a
  virtual X server (Xvfb) for each MATLAB job.
- **Python 3.11 or later**, with the package's dependencies and pytest; and
  git.
- **For the GPU arm**, a GPU partition, and CuPy where the Python side runs. The
  worked profile loads CuPy from the cluster's modules.

## Setup

1. **Clone both repositories side by side**, and link the package's source tree
   into this checkout as `src`:

   ```bash
   git clone https://github.com/angusRobertson/spintropy.git
   git clone <this repository's URL> spintropy-capture
   cd spintropy-capture
   ln -s ../spintropy/src src
   ```

2. **Make a new Python environment at `.venv` in this checkout**, with the
   package installed from that checkout. Every script and job script runs
   `.venv/bin/python` of this checkout. The environment must be new: a
   spintropy already installed in it is the one every run imports, and nothing
   checks which one that is. Installed this way, `import spintropy` reads the
   files the `src` link shows, so every example the harness runs is the
   package checkout's code. Where Python 3.11 or later is on the path:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -e ../spintropy pytest
   ```

   On COSMOS the plain `python3` is 3.9, older than the package allows, and
   numpy and scipy are built for the cluster as modules. The published run's
   environment was made on the modules' Python. A `.pth` file inside the
   environment names the directories the modules put on `PYTHONPATH`, so that
   `.venv/bin/python` sees their packages with no module loaded. The install
   is constrained to the versions the modules provide, so that pip never
   installs a second numpy:

   ```bash
   module load GCC/14.3.0 SciPy-bundle/2025.07
   python3 -m venv .venv
   site=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
   echo "$PYTHONPATH" | tr ':' '\n' | sed '/^$/d' > "$site/cluster_modules.pth"
   .venv/bin/python -m pip list --format=freeze $(echo "$PYTHONPATH" | tr ':' '\n' | sed '/^$/d; s/^/--path /') \
       > .venv/module-constraints.txt
   .venv/bin/python -m pip install --constraint .venv/module-constraints.txt -e ../spintropy pytest
   module purge    # loaded modules put their PYTHONPATH ahead of the environment's own packages
   ```

3. **Rebuild the MATLAB reference** into `Spinach-main-live/`, where every
   script looks for it:

   ```bash
   .venv/bin/python scripts/sync_reference.py
   ```

   It clones from GitHub; `--url` names another clone of upstream, a local path
   included, and `--dest` another directory. It refuses to write into one that
   exists.

4. **Describe your account**: copy the template, and set `HOST_SLURM_ACCOUNT`
   in the copy. `scripts/submit/slurm/submit.sh` refuses to submit without an
   account. On a cluster other than the worked example, also write a profile
   (see "Adapting it to another site"). On a workstation, name its profile in
   the copy instead, and no account is needed (see "On a workstation").

   ```bash
   cp scripts/host.conf.example scripts/host.conf
   ```

5. **Name the package's checkout**, so that the sweep watches it:

   ```bash
   export SPINTROPY_REPO="$(cd ../spintropy && pwd)"
   ```

   `start` records the package's commit, and the sweep halts if the package's
   `src/` changes while it runs. `plan` and `start` refuse a `SPINTROPY_REPO`
   that is not the root of a git checkout with a commit and a `src/` directory.
   Without the variable, git is asked of this repository, which sees nothing
   change behind the `src` link.

6. **Run the harness's tests**, in a job. Each job's output is
   `tmp/slurm/<job name>-<job id>.out`.

   ```bash
   bash scripts/submit/slurm/submit.sh -c 4 -t 0:30:00 scripts/submit/slurm/job.sbatch -- \
       .venv/bin/python -m pytest -q
   ```

## One example by hand

`nmr_liquids/cosy90_rotenone` is a short example on both sides. The Python side,
in a job:

```bash
bash scripts/submit/slurm/submit.sh -c 4 -t 0:30:00 scripts/submit/slurm/job.sbatch -- \
    .venv/bin/python scripts/run_example.py src/spintropy/examples/nmr_liquids/cosy90_rotenone.py \
    --plots-dir tmp/hand/python-plots --capture-dir tmp/hand/python-data --workdir tmp/hand/cwd
```

The capture is `tmp/hand/python-data/nmr_liquids__cosy90_rotenone.npz`: the
roster path without `.py`, with `/` written as `__`. The last line of the
output is `COMPUTE_S`, the seconds of the example body. `--workdir` runs the
example in a directory of its own, which must be new or empty.

The MATLAB side, in a job. The example draws a figure before it captures, and
R2025b aborts at the first figure it draws without a display, so the job first
starts the virtual display the profile provides, as every MATLAB job of the
sweep does. The command reads the host profile
(`scripts/lib/host_profile.sh`), whose `MATLAB` names the binary; the profile's
`host_env_setup matlab` starts the display, and `host_env_teardown` stops it.
Every argument of `run_example` must be absolute; `$PWD` is expanded when the
job is submitted, from this checkout:

```bash
bash scripts/submit/slurm/submit.sh -c 4 -t 0:30:00 scripts/submit/slurm/job.sbatch -- \
    bash -c '. scripts/lib/host_profile.sh && host_env_setup matlab && trap host_env_teardown EXIT && "$MATLAB" -batch "$1"' matlab \
    "addpath('$PWD/scripts/matlab_benchmarks'); run_example('$PWD/Validation/matlab-examples/nmr_liquids/cosy90_rotenone.m','$PWD/tmp/hand/matlab-plots','$PWD/tmp/hand/matlab-data')"
```

The capture is `tmp/hand/matlab-data/nmr_liquids__cosy90_rotenone.mat`. Run by
hand, outside the sweep, `run_example.m` runs Spinach in `Spinach-main-live/`
itself, on one computational thread, and `parfor` opens no pool by itself,
until the example's `create()` opens Spinach's own pool and gives the head
process every core ([On a workstation](#on-a-workstation)). Spinach writes
cache files beside its own code there. A sweep started while
the reference has such changes halts at its first relay run (`start` itself
succeeds), so remove what a run by hand added:
`git -C Spinach-main-live status --porcelain` lists it.

Through the sweep, both sides run exactly as the published run ran them, and
their captures land where the comparison reads them:

```bash
mkdir -p tmp && echo nmr_liquids/cosy90_rotenone.py > tmp/one.txt
.venv/bin/python scripts/oneoff_sweep.py plan --examples tmp/one.txt
.venv/bin/python scripts/oneoff_sweep.py start runs/one --examples tmp/one.txt --keep-captures
.venv/bin/python scripts/oneoff_sweep.py status runs/one
```

## The sweep

```bash
.venv/bin/python scripts/oneoff_sweep.py plan                # sizes, bands and the core-hours reserved; writes nothing
.venv/bin/python scripts/oneoff_sweep.py start runs/cpu      # start, or resume, a sweep
.venv/bin/python scripts/oneoff_sweep.py status runs/cpu
.venv/bin/python scripts/oneoff_sweep.py stop runs/cpu [--arrays]
```

- **`start RUNDIR`** writes `RUNDIR/oneoff.conf` and freezes the example lists.
  It moves the old captures, figures, composites and terminal output under
  `Validation/` aside, to
  `*.superseded-<stamp>`, unless `--keep-captures` is given. Then it queues the
  relay: a one-CPU job that queues its own next run every five minutes until
  nothing is owed.
- **Each relay run** merges the fragments that finished tasks wrote, and
  decides what each example still needs: a side capped for memory moves both
  sides a rung up the core ladder, and a timeout below its cap is retried once
  at the cap. It writes the stage ledgers, rebuilds the runtime tables, and
  submits what is owed within the sweep's limits.
- **The selection**: `--only TIERS` (seconds, minutes, hours, unknown),
  `--examples FILE`, `--include-infeasible` (with `--examples`), and
  `--sizes FILE` to give named examples a size and a cap by hand.
- **The rest**: `--account NAME` bills another account, `--output-root DIR`
  writes the captures elsewhere, and `--no-tables` leaves the runtime tables
  alone.
- **A halt** writes `RUNDIR/HALTED.txt` and stops. It halts when the reference
  is dirty or has moved, when the package's `src/` has changed, or when most of
  one relay run's new attempts failed, at least ten of them, which points at
  the system rather than at the examples. Read the file, put the fault right,
  remove the file, and `start` again.
- **The results**, each in a pair of folders named for its side: the captures
  in `Validation/python-data/` and `Validation/matlab-data/`, the figures in
  `python-plots/` and `matlab-plots/`, and each side's terminal output in
  `python-text/` and `matlab-text/`, one file for an example under its
  capture's name. The ledgers are under RUNDIR, and the runtime tables in
  `Validation/`. This repository ignores `runs/`, so
  RUNDIRs can live there.

## The GPU arm

`start RUNDIR --device gpu` runs the plan of a CPU sweep a second time, on the
host's GPU nodes. It uses the partition `--gpu-partition NAME` names, or else
the profile's `HOST_SLURM_GPU_PARTITION`, with one GPU per task and at most 36
tasks in flight. It writes into `ValidationGPU/`, laid out as `Validation/` is,
with runtime tables of its own. `--force-gpu FILE` names examples whose Python
side is made to use the GPU although it does not ask for it. A GPU sweep runs
beside a CPU sweep: their job names and output roots differ, so neither counts,
cancels or moves aside the other's work. `start` refuses a second sweep on the
same device, and `start --tag NAME` runs a side run beside either, under job
names of its own. A partition whose time limit is shorter than a task's cap
refuses that task, so cap a long example with `--sizes`. Its captures are
checked against the CPU sweep's key by key:

```bash
.venv/bin/python scripts/compare_captures.py Validation/python-data ValidationGPU/python-data
```

## The pool-timing table

Each job records how many parallel pools its run opened and how long opening
them took. The relay keeps these in `RUNDIR/pool.tsv`, a row for each job, with the
columns `task`, `example`, `side`, `device`, `pool_opens` and `pool_s`. The
MATLAB side is timed through `scripts/matlab_benchmarks/pool_timing_shim/`,
which wraps `parpool` and prints `SPINTROPY_POOL_OPEN_S` for each pool opened.
`COMPUTE_S` includes those seconds, so a run's time without its pool's opening
is `COMPUTE_S` less `pool_s`. The Python side is not timed yet: its rows read
0 and `-`. No verdict reads this table.

## The comparison

```bash
bash scripts/submit/slurm/submit.sh -c 4 -t 1:00:00 scripts/submit/slurm/job.sbatch -- \
    .venv/bin/python scripts/compare_corpus.py build
.venv/bin/python scripts/compare_corpus.py report
```

`build` writes `Validation/parity_comparison.tsv`, and the date it was built
beside it in `Validation/parity_comparison.built`. `report` summarises the
table. `captures` audits the two capture directories before a build, and exits
1 on a capture that names no example of the roster, or whose example has
changed since it was captured.

The figures are compared by eye, and counted. Both runners save an example's
figures as `<capture key>_fig<NNN>.png`, the key that names its capture: its
roster path with `/` as `__` and no extension, as in
`kinetics__glucose_exsy_a_fig001.png`, so two examples of one file name in
different folders keep their figures apart. Before an example runs, each
runner deletes the figures under its key that an earlier run left in the
folder, and nothing else. Python's go into
`Validation/python-plots/`, at each `plt.show()` and for the figures still
open when the example ends. MATLAB's go into `Validation/matlab-plots/`, for
the figures open when the example ends. For every file name both hold,
`scripts/compare_figures.py` writes one composite of that name into
`Validation/figureComparison/`, MATLAB's figure on the left and Python's on
the right, neither resampled:

```bash
bash scripts/submit/slurm/submit.sh -c 1 -t 0:30:00 scripts/submit/slurm/job.sbatch -- \
    .venv/bin/python scripts/compare_figures.py Validation
```

It is also a check. An example that passed on both sides should hold the same
figures on both, so the script lists every example whose two sides hold
different file names. It exits 1 unless a runtime table says that a side of
each did not pass, so a root with no tables fails on every difference.
`--plan` prints the pairing and the check and writes nothing. Name
`ValidationGPU` for a GPU sweep's figures. The composites of an example listed
in `Validation/corpus/nondeterministic_examples.txt` (it draws random numbers),
`Validation/corpus/unreproducible_optimisations.txt` (its optimisation ends
on a result that is not reproducible) or
`Validation/corpus/partly_nondeterministic_examples.txt` (it is compared, and
one of its figures still depends on a random number, a free choice of the
solver or a clock) say so in blue under the two figures, because their figures
differ without a defect.

`start` renames the two figure folders, the composites and the two text
folders aside with the captures, so a sweep's output is its own. Under `--keep-captures` they
stay, and a figure an earlier run saved, and this run did not replace, shows
by the date in its caption.

The physics tests run in a job of their own, and write
`Validation/test_parity.tsv`:

```bash
bash scripts/submit/slurm/submit.sh -c 4 -t 2:30:00 scripts/submit/slurm/job.sbatch -- bash scripts/run_test_parity.sh
```

It exits 6 when the MATLAB stage changed a tracked file of
`Spinach-main-live/`, which it does not restore; the table is still written.

## On a workstation

**Choosing it.** In `scripts/host.conf` (copied from
`scripts/host.conf.example`), set
`HOST_PROFILE="${HOST_PROFILE:-workstation}"`. The profile,
`scripts/hosts/workstation.sh`, names no scheduler, so the runners compute in
the shell that starts them, and puts a run's throwaway files in `tmp/`. It is
never detected. Name the MATLAB binary in the same file
(`MATLAB="${MATLAB:-/path/to/bin/matlab}"`) when it is neither
`/usr/local/bin/matlab` nor the first `matlab` on `PATH`.

**What runs here.** Every command below runs from the repository root, without
`submit.sh` or `job.sbatch`. A command that carries `taskset -c 0-3` is held to
four CPUs; name CPUs the shell owns (`taskset -cp $$` prints them). `TMPDIR`
keeps MATLAB's and Python's temporary files off `/tmp`:

```bash
mkdir -p tmp
TMPDIR="$PWD/tmp" taskset -c 0-3 .venv/bin/python scripts/run_example.py \
    src/spintropy/examples/nmr_liquids/cosy90_rotenone.py \
    --plots-dir tmp/hand/python-plots --capture-dir tmp/hand/python-data --workdir tmp/hand/cwd
TMPDIR="$PWD/tmp" taskset -c 0-3 matlab -batch \
    "addpath('$PWD/scripts/matlab_benchmarks'); run_example('$PWD/Validation/matlab-examples/nmr_liquids/cosy90_rotenone.m','$PWD/tmp/hand/matlab-plots','$PWD/tmp/hand/matlab-data')"
```

The Python side is the command of [One example by hand](#one-example-by-hand),
run directly, and its capture lands at the same path. The MATLAB side draws a
figure before it captures, so it needs a display: a desktop session has one,
and on a box without one the command runs under a virtual X server, with
`xvfb-run -a` in front of `matlab`. Write the binary's path in place of
`matlab` when it is not on `PATH`.

The physics-test parity runner runs as it is. It pins itself to the first four
CPUs the shell owns (`TASKSET_CPUS` names others), and points MATLAB's
`TMPDIR` at the profile's scratch. On a box without a display,
`TMPDIR="$PWD/tmp" xvfb-run -a bash scripts/run_test_parity.sh` gives its
MATLAB one; `TMPDIR` goes in front because the runner sets its own only once
it starts:

```bash
bash scripts/run_test_parity.sh
```

The comparison runs directly too:

```bash
TMPDIR="$PWD/tmp" taskset -c 0-3 .venv/bin/python scripts/compare_corpus.py build
.venv/bin/python scripts/compare_corpus.py report
.venv/bin/python scripts/compare_figures.py Validation
```

The instrumenter (`scripts/instrument_examples.py`) and the capture manifest
(`scripts/capture_keys.py`) need no scheduler either, and run directly. The
runtime-table builders (`scripts/example_runtimes.py`,
`scripts/matlab_runtimes.py`) run directly too, but read the ledgers a sweep
writes, so their input comes from the HPC path.

**What does not.** The sweep, `scripts/oneoff_sweep.py`, runs on HPC only: it
submits SLURM job arrays, and its job script reads SLURM's environment.

**Cautions on one box.**

- **MATLAB's own process count.** Run by hand, `run_example.m` sets one
  computational thread and stops `parfor` from opening a pool by itself. An
  example whose `create()` starts Spinach's own pool still starts it: by
  default Spinach opens `feature('numcores')` less one workers, and gives the
  head process every core. `feature('numcores')` follows the CPU mask, so
  `taskset` bounds the pool, the head and the threads together. Without it they
  are sized to the whole box.
- **Memory.** Nothing on this path caps an example's memory. On HPC each
  example runs in a job step with a memory limit; on one box a large example
  takes what the box has, so run large ones one at a time.
- **Temporary files.** `TMPDIR` off `/tmp`, as above: the root disk of the box
  can fill.
- **The reference.** Run by hand, MATLAB runs Spinach in `Spinach-main-live/`
  itself, and Spinach writes cache files beside its own code there, as
  [One example by hand](#one-example-by-hand) says. Remove what a run added:
  `git -C Spinach-main-live status --porcelain` lists it.
- **The timings are that box's.** A runtime measured on a workstation describes
  that box, its CPUs and its load. It is not comparable with the published
  run's runtime tables.

## Adapting it to another site

**The host profile.** `scripts/lib/host_profile.sh` detects the profile, from
the SLURM cluster's name, and loads `scripts/hosts/<profile>.sh`. Settings
take effect in this order, the first winning: the environment, then
`scripts/host.conf`, then the profile, then what is derived from the machine.
A box with no scheduler takes the workstation profile
([On a workstation](#on-a-workstation)). For another cluster:

1. Copy `scripts/hosts/cosmos.sh` to `scripts/hosts/<name>.sh`.
2. Set `HOST_PROFILE=<name>` in `scripts/host.conf`.
3. Change, in your copy, `MATLAB` (the binary), `HOST_LABEL`,
   `HOST_SLURM_CPU_PARTITION`, `HOST_SLURM_GPU_PARTITION`, `HOST_GPU_MODULES`,
   `HOST_XVFB_MODULES` and `GUARDS_SCRATCH_ROOT` (a job's own scratch
   directory).
4. Change `host_env_setup` and `host_env_teardown` to what your cluster needs:
   which modules to load for each kind of work, and the virtual X server for
   MATLAB.

**The site's numbers.** A few constants of the generic code are the worked
site's, and each is marked so in its file:

- `scripts/lib/oneoff_sizing.py`:
  - `LADDER`, the core counts up to one node (48 there);
  - `MB_PER_CORE`, the memory a job asks for each core (5,300 MB there, and the
    same number in `#SBATCH --mem-per-cpu` of
    `scripts/submit/slurm/oneoff.sbatch`);
  - `TOP_RUNG_MB_PER_CORE`, what one node holds, shared over its cores;
  - `COSMOS_SINCE`, from which date a runtime row was measured there.
- `scripts/oneoff_sweep.py`:
  - `MAX_JOBS` and `MAX_CPUS`, the tasks and CPUs in flight (270 and 900);
  - `MAX_GPU_JOBS` (36);
  - `MAX_SUBMIT`, the jobs SLURM lets one user queue (300);
  - `MAX_JOB_TIME_S`, the longest job (7 days);
  - `EXCLUDE_NODES`, nodes no array may use.

## Licence

The harness is released under the MIT licence; see [`LICENSE`](LICENSE).

The files under `Validation/matlab-examples/` and `Validation/spinach-overlay/`
are MATLAB Spinach's: the former are Spinach's examples with one capture call
added to each. They are under Spinach's own MIT licence, whose notice is in
[`LICENSE.spinach`](LICENSE.spinach) and in
`Validation/spinach-overlay/NOTICE.md`.

If you use the harness, cite the paper (see the top of this file) and Spinach:

> H.J. Hogben, M. Krzystyniak, G.T.P. Charnock, P.J. Hore, I. Kuprov,
> "Spinach — a software library for simulation of spin dynamics in large spin
> systems", *Journal of Magnetic Resonance* **208** (2011) 179–194.
> [doi:10.1016/j.jmr.2010.11.008](https://doi.org/10.1016/j.jmr.2010.11.008)
