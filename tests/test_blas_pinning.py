"""The example runner must pin BLAS before numpy loads.

Worker processes and BLAS threads are alternatives, never companions. An
example that reaches ``parfor()`` opens one worker per core; each worker left
unpinned opens its own thread pool across the whole affinity mask, and the same
code runs several times slower.

**The workers are not this file's problem.** ``parfor()`` pins each one through
``threadpoolctl``, which drives the loaded library's own API and so works after
the thread count has been read from the environment. What is left for the
runner is the *client* process — the example's own arithmetic, outside any
pool, which the environment is still the only way to reach.

That is worth doing where several examples share a box, each confined to one
core by ``taskset``, and a full-width BLAS in the client oversubscribes it.
Where the example owns several cores, a client pinned to one thread gives up
the speed a wide BLAS buys on a dense body. This file deliberately does not
answer which is right, because the runner uses ``setdefault``: a runner that
sets the variables, as the one-off job sets them to its allocation's CPUs,
keeps its own value.

``scripts/run_example.py`` is the entry point for every example, batch or
ad hoc. The regression this file exists to catch is somebody moving the pinning
block below an import that pulls numpy in — which is silent, because the
program still works, only slower.
"""

from __future__ import annotations

import os
import runpy

import pytest

from _paths import ROOT

RUNNER = ROOT / 'scripts' / 'run_example.py'

#: Every backend in this stack that reads a thread count from the environment.
THREAD_VARS = (
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
)


def _run_the_runner_without_running_an_example():
    """Execute the module top level only; the __main__ guard does not fire."""
    runpy.run_path(str(RUNNER), run_name='not_main')


class TestTheRunnerPinsBlas:
    def test_it_sets_every_thread_variable_when_none_is_set(self, monkeypatch):
        for name in THREAD_VARS:
            monkeypatch.delenv(name, raising=False)
        _run_the_runner_without_running_an_example()
        assert {name: os.environ.get(name) for name in THREAD_VARS} == dict.fromkeys(THREAD_VARS, '1')

    def test_it_does_not_override_an_explicit_setting(self, monkeypatch):
        """A runner that gives an example several CPUs, as the one-off job does,
        sets the thread count to them deliberately, so setdefault must leave it
        alone."""
        for name in THREAD_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('OMP_NUM_THREADS', '28')
        _run_the_runner_without_running_an_example()
        assert os.environ['OMP_NUM_THREADS'] == '28'
        assert os.environ['MKL_NUM_THREADS'] == '1'


class TestThePinningHappensBeforeNumpyCanLoad:
    """A static check, because the dynamic one above passes either way.

    Once numpy is imported the thread count is fixed, so a pinning block that
    has drifted below `import matplotlib` still sets the variables and still
    does nothing. Only source order can catch that.
    """

    @pytest.fixture(scope='class')
    def source(self):
        return RUNNER.read_text().splitlines()

    def _first_line_matching(self, source, needle):
        return next((n for n, line in enumerate(source) if needle in line), None)

    def test_the_setdefault_block_precedes_the_matplotlib_import(self, source):
        pinning = self._first_line_matching(source, 'os.environ.setdefault(_threads_var')
        matplotlib = self._first_line_matching(source, 'import matplotlib')
        assert pinning is not None, 'the BLAS pinning block has gone from run_example.py'
        assert matplotlib is not None
        assert pinning < matplotlib, (
            f'BLAS pinning at line {pinning + 1} comes after `import matplotlib` at '
            f'line {matplotlib + 1}; numpy will already have fixed its thread count'
        )

    def test_nothing_imports_numpy_above_the_pinning_block(self, source):
        pinning = self._first_line_matching(source, 'os.environ.setdefault(_threads_var')
        above = source[:pinning]
        offenders = [
            line.strip()
            for line in above
            if line.startswith(('import ', 'from '))
            and line.split()[1].split('.')[0] not in ('sys', 'os', 'time', 'traceback', '__future__')
        ]
        assert not offenders, f'these imports run before BLAS is pinned: {offenders}'

    def test_every_variable_this_file_names_is_one_the_runner_sets(self, source):
        """THREAD_VARS is the list; a name in it the runner never sets is a hole.

        The check that the list is *complete* lives where a missing name would
        show: test_parallel.py unsets it and refuses to draw a conclusion if
        the client still comes up at one thread.
        """
        for name in THREAD_VARS:
            assert any(name in line for line in source), f'{name} is named here but never set by the runner'
