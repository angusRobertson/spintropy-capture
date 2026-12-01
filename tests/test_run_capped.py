"""run_capped.py's start and exit watchdogs, and the limits its memory kills name.

THE FAILURES THIS PINS. A MATLAB that never starts prints nothing, not even
the MATLAB_RELEASE line that comes before any example, and holds its cores to
its timeout. A MATLAB that prints run_example.m's COMPUTE_S line and never
exits holds its cores after its example has ended, and is booked TIMEOUT with
its capture withheld. And a kill on swap that printed --limit-gb, which a
one-off job sets to twice its memory, would name a ceiling the job never had.

THE CONTRACT. With --watch-file naming the file the command's output goes to:

* --start-pattern with --start-deadline: no line matching the pattern by the
  deadline kills the command, and run_capped exits 75, no verdict;
* --done-pattern with --exit-grace: a command still running that long after a
  line matching the pattern is killed, and run_capped exits with the status the
  command stated on an ``EXAMPLE_EXIT <status>`` line before it, or 75 when it
  stated none. A timeout that comes first keeps the stated status too;
* a command that exits by itself keeps its own exit status;
* only whole lines written after run_capped started count;
* a misuse of the options is refused before the command starts.

The swap kill names the cgroup's memory.max, and the kill on summed RSS names
--limit-gb. run_example.m prints the status line, on stdout, before COMPUTE_S.

Each case runs run_capped.py as a job script does, as a process whose output,
and its command's, goes to one log, which --watch-file names. Small Python
programs stand in for MATLAB. The script comes from SCRIPTS_UNDER_TEST (the
repository by default), so that a run against an older copy, or a mutant,
points there.

REAL LOGS. Beside those programs, bytes that MATLAB itself wrote are replayed:
the start lines R2025b prints, where the start line is not the first; the ends
of the logs of two sweep attempts that never exited; and logs of a test job
where R2025b ran run_example.m and then hung at exit. A run hung
at exit must end at the grace with the status the same run has when MATLAB
exits by itself. And the lines that spinach_fix_path.m and run_example.m print
are formed from their own fprintf formats, so that a change to either which the
watched patterns no longer match fails here.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from _paths import ROOT

#: Where the scripts under test come from: the repository, or an older or mutated copy.
SOURCE = Path(os.environ.get('SCRIPTS_UNDER_TEST', str(ROOT)))
RUN_CAPPED = SOURCE / 'scripts' / 'run_capped.py'
RUN_EXAMPLE_M = SOURCE / 'scripts' / 'matlab_benchmarks' / 'run_example.m'

#: The exit status for no verdict, which a job script books apart from a failure.
NO_VERDICT = 75

#: How long a payload sleeps when it hangs, and the most a run may take to count
#: as ended by run_capped rather than by the payload's own end.
PAYLOAD_SLEEP_S = 30
QUICK_S = 15

#: A command that prints nothing, as a MATLAB that never starts does.
SILENT = f'import time\ntime.sleep({PAYLOAD_SLEEP_S})\n'

#: The same, as a command line for a run of run_capped's main() in this process.
SLEEPER = [sys.executable, '-c', SILENT]


@dataclass
class Finished:
    """What one run of run_capped.py left: its exit status, its log, and how long it took."""

    returncode: int
    log: str
    elapsed_s: float


def finished_lines(status: int) -> str:
    """The lines a run that finished prints: the release, the stated status and COMPUTE_S."""
    return f"print('MATLAB_RELEASE R2025b')\nprint('EXAMPLE_EXIT {status}')\nprint('COMPUTE_S 0.100')\n"


def hangs_after_finishing(status: int) -> str:
    """A command that finishes, states its status and then does not exit, as a MATLAB hung at exit does."""
    return f'import time\n{finished_lines(status)}time.sleep({PAYLOAD_SLEEP_S})\n'


def exits_after_finishing(stated: int, own: int) -> str:
    """A command that finishes, states one status and exits by itself with another, inside the grace.

    It waits a second first, so that run_capped has read its done line before it exits.
    """
    return f'import sys, time\n{finished_lines(stated)}time.sleep(1)\nsys.exit({own})\n'


def watch_options(log: Path, start_deadline: float = 10.0, exit_grace: float = 1.0) -> list[str]:
    """The watchdogs as a one-off job arms them for MATLAB, with short times."""
    return [
        '--watch-file',
        str(log),
        '--start-pattern',
        '^MATLAB_RELEASE ',
        '--start-deadline',
        str(start_deadline),
        '--done-pattern',
        '^COMPUTE_S ',
        '--exit-grace',
        str(exit_grace),
    ]


def run_capped(log: Path, payload: str, options: list[str]) -> Finished:
    """run_capped.py over a Python payload, with both programs' output appended to log."""
    log.touch()
    command = [
        sys.executable,
        str(RUN_CAPPED),
        '--interval',
        '0.05',
        *options,
        '--',
        sys.executable,
        '-u',
        '-c',
        payload,
    ]
    began = time.monotonic()
    with open(log, 'ab') as output:
        returncode = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=120).returncode
    return Finished(returncode, log.read_text(errors='replace'), time.monotonic() - began)


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """run_capped.py under test, imported from its file."""
    spec = importlib.util.spec_from_file_location('run_capped_under_test', RUN_CAPPED)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, loaded)
    spec.loader.exec_module(loaded)
    return loaded


class TestStartWatchdog:
    """A command that has printed no start line by the deadline is killed, with no verdict."""

    def test_a_silent_command_is_killed_at_the_deadline_with_no_verdict(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        peak, started = tmp_path / 'rss', tmp_path / 'rss.started'
        options = ['--timeout', '60', '--peak-file', str(peak), '--started-file', str(started)]
        finished = run_capped(log, SILENT, [*options, *watch_options(log, start_deadline=1)])
        assert finished.returncode == NO_VERDICT, finished.log
        assert finished.elapsed_s < QUICK_S, f'it ran {finished.elapsed_s:.1f}s, so the deadline did not end it'
        assert "'^MATLAB_RELEASE '" in finished.log
        assert 'no verdict' in finished.log

        # Both markers, so that a job script reads the exit status as this
        # process's report, not as a launch that failed or a step killed from outside
        assert started.is_file() and peak.is_file()

    def test_a_command_that_started_runs_past_the_deadline(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        payload = f"import time\nprint('MATLAB_RELEASE R2025b')\ntime.sleep(3)\n{finished_lines(0)}"
        finished = run_capped(log, payload, watch_options(log, start_deadline=1, exit_grace=60))
        assert finished.returncode == 0, finished.log
        assert finished.elapsed_s >= 3

    def test_lines_written_before_the_start_do_not_count(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        log.write_text('MATLAB_RELEASE R2025b\nEXAMPLE_EXIT 0\nCOMPUTE_S 1.000\n')
        finished = run_capped(log, SILENT, watch_options(log, start_deadline=1))
        assert finished.returncode == NO_VERDICT, finished.log


class TestExitWatchdog:
    """A command that does not exit after its done line is killed, and keeps the status it stated."""

    @pytest.mark.parametrize('status', [0, 1])
    def test_a_command_hung_after_its_done_line_exits_with_its_stated_status(self, tmp_path: Path, status: int) -> None:
        log = tmp_path / 'example.log'
        finished = run_capped(log, hangs_after_finishing(status), ['--timeout', '60', *watch_options(log)])
        assert finished.returncode == status, finished.log
        assert finished.elapsed_s < QUICK_S, f'it ran {finished.elapsed_s:.1f}s, so the grace did not end it'
        assert f'its stated status, {status}, is the verdict' in finished.log

    def test_a_status_read_before_the_done_line_still_counts(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        payload = (
            "import time\nprint('MATLAB_RELEASE R2025b')\nprint('EXAMPLE_EXIT 1')\ntime.sleep(1)\n"
            f"print('COMPUTE_S 0.100')\ntime.sleep({PAYLOAD_SLEEP_S})\n"
        )
        finished = run_capped(log, payload, watch_options(log))
        assert finished.returncode == 1, finished.log

    def test_a_status_line_written_in_two_parts_is_read_whole(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        payload = (
            "import sys, time\nprint('MATLAB_RELEASE R2025b')\n"
            "sys.stdout.write('EXAMPLE_EX')\nsys.stdout.flush()\ntime.sleep(0.5)\n"
            "sys.stdout.write('IT 1\\nCOMPUTE_S 0.100\\n')\nsys.stdout.flush()\n"
            f'time.sleep({PAYLOAD_SLEEP_S})\n'
        )
        finished = run_capped(log, payload, watch_options(log))
        assert finished.returncode == 1, finished.log

    def test_a_done_line_with_no_stated_status_is_no_verdict(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        payload = (
            f"import time\nprint('MATLAB_RELEASE R2025b')\nprint('COMPUTE_S 0.100')\ntime.sleep({PAYLOAD_SLEEP_S})\n"
        )
        finished = run_capped(log, payload, watch_options(log))
        assert finished.returncode == NO_VERDICT, finished.log
        assert finished.elapsed_s < QUICK_S
        assert 'no verdict' in finished.log

    def test_a_timeout_after_the_done_line_keeps_the_stated_status(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        finished = run_capped(log, hangs_after_finishing(1), ['--timeout', '2', *watch_options(log, exit_grace=60)])
        assert finished.returncode == 1, finished.log
        assert finished.elapsed_s < QUICK_S
        assert 'by the timeout' in finished.log

    @pytest.mark.parametrize('status', [0, 1])
    def test_a_command_that_exits_by_itself_is_not_held_for_the_grace(self, tmp_path: Path, status: int) -> None:
        log = tmp_path / 'example.log'
        payload = exits_after_finishing(stated=status, own=status)
        finished = run_capped(log, payload, watch_options(log, exit_grace=60))
        assert finished.returncode == status, finished.log
        assert finished.elapsed_s < QUICK_S

    def test_a_command_that_exits_by_itself_keeps_its_own_status(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        finished = run_capped(log, exits_after_finishing(stated=0, own=3), watch_options(log, exit_grace=60))
        assert finished.returncode == 3, finished.log

    def test_a_command_with_no_done_line_still_times_out(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        payload = f"import time\nprint('MATLAB_RELEASE R2025b')\ntime.sleep({PAYLOAD_SLEEP_S})\n"
        finished = run_capped(log, payload, ['--timeout', '2', *watch_options(log)])
        assert finished.returncode == 124, finished.log
        assert finished.elapsed_s < QUICK_S


class TestOptions:
    """A misuse of the watch options is refused before the command starts."""

    @pytest.mark.parametrize(
        'options',
        [
            ['--start-pattern', '^MATLAB_RELEASE ', '--start-deadline', '5'],
            ['--watch-file', '{log}', '--start-pattern', '^MATLAB_RELEASE '],
            ['--watch-file', '{log}', '--start-deadline', '5'],
            ['--watch-file', '{log}', '--done-pattern', '^COMPUTE_S '],
            ['--watch-file', '{log}', '--exit-grace', '5'],
            ['--watch-file', '{log}'],
            ['--watch-file', '{missing}', '--start-pattern', '^MATLAB_RELEASE ', '--start-deadline', '5'],
            ['--watch-file', '{log}', '--start-pattern', '(', '--start-deadline', '5'],
            ['--watch-file', '{log}', '--start-pattern', '', '--start-deadline', '5'],
            ['--watch-file', '{log}', '--done-pattern', '^COMPUTE_S ', '--exit-grace', '0'],
            ['--watch-file', '{log}', '--start-pattern', '^MATLAB_RELEASE ', '--start-deadline', '-1'],
        ],
        ids=[
            'no-watch-file',
            'no-start-deadline',
            'no-start-pattern',
            'no-exit-grace',
            'no-done-pattern',
            'nothing-to-watch',
            'missing-file',
            'bad-regex',
            'empty-pattern',
            'zero-grace',
            'negative-deadline',
        ],
    )
    def test_a_misuse_is_refused_before_the_command_starts(self, tmp_path: Path, options: list[str]) -> None:
        log = tmp_path / 'example.log'
        log.touch()
        marker = tmp_path / 'ran'
        given = [option.format(log=log, missing=tmp_path / 'absent.log') for option in options]
        finished = run_capped(tmp_path / 'run_capped.log', f'open({str(marker)!r}, "w").close()', given)
        assert finished.returncode == 2, finished.log
        assert not marker.exists(), 'the command ran although its options were refused'

    def test_without_the_watch_options_a_silent_command_runs_to_its_end(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        finished = run_capped(log, 'import time\ntime.sleep(1.5)\n', [])
        assert finished.returncode == 0, finished.log


class TestKillMessages:
    """Each memory kill names the limit that fired."""

    def test_the_swap_kill_names_the_cgroups_memory_limit_not_limit_gb(
        self, tmp_path: Path, module: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # A step's cgroup as SLURM lays one out: the limit on the step's user/
        # cgroup, none on the task's own, and pages of the task in swap
        task = tmp_path / 'cg' / 'step_0' / 'user' / 'task_0'
        task.mkdir(parents=True)
        (task / 'cgroup.procs').write_text('')
        (task / 'memory.max').write_text('max\n')
        (task / 'memory.swap.current').write_text(f'{5 * 2**20}\n')
        (task.parent / 'memory.max').write_text(f'{2 * 2**30}\n')
        (task.parent.parent / 'memory.max').write_text('max\n')
        monkeypatch.setattr(module, 'own_cgroup_procs', lambda: str(task / 'cgroup.procs'))
        monkeypatch.setattr(
            sys,
            'argv',
            ['run_capped.py', '--scan', 'cgroup', '--limit-gb', '4', '--interval', '0.05', '--', *SLEEPER],
        )

        assert module.main() == 137
        message = capsys.readouterr().err
        assert 'memory.max: 2.0 GiB' in message, message
        assert '4.0 GB' not in message, f'the swap kill names the summed-RSS limit: {message}'

    def test_the_summed_rss_kill_names_limit_gb(self, tmp_path: Path) -> None:
        log = tmp_path / 'example.log'
        finished = run_capped(log, SILENT, ['--limit-gb', '0.001', '--timeout', '60'])
        assert finished.returncode == 137, finished.log
        assert 'summed-RSS limit (--limit-gb)' in finished.log

    def test_the_memory_limit_is_the_smallest_in_the_chain(self, tmp_path: Path, module: ModuleType) -> None:
        task = tmp_path / 'job_1' / 'step_0' / 'user' / 'task_0'
        task.mkdir(parents=True)
        (task / 'memory.max').write_text('max\n')
        (task.parent / 'memory.max').write_text(f'{3 * 2**30}\n')
        (task.parent.parent / 'memory.max').write_text('max\n')
        (task.parent.parent.parent / 'memory.max').write_text(f'{2 * 2**30}\n')
        assert module.cgroup_memory_max(str(task / 'cgroup.procs')) == 2 * 2**30

        # No number anywhere in the chain is no limit
        free = tmp_path / 'free' / 'task_0'
        free.mkdir(parents=True)
        (free / 'memory.max').write_text('max\n')
        assert module.cgroup_memory_max(str(free / 'cgroup.procs')) is None


class TestRunExampleStatesItsVerdict:
    """run_example.m prints the status line run_capped reads, on stdout, before COMPUTE_S."""

    def test_the_status_line_comes_after_the_figures_and_before_compute_s(self, module: ModuleType) -> None:
        source = RUN_EXAMPLE_M.read_text()
        status_call = re.search(r"fprintf\(1, '([^']*EXAMPLE_EXIT[^']*)', failed\);", source)
        assert status_call is not None, 'run_example.m prints no EXAMPLE_EXIT line on stdout'
        compute_call = source.index("fprintf(1, 'COMPUTE_S %.3f\\n', compute_s);")
        figures_call = source.index('save_open_figures(plots_dir, example_name);')
        assert figures_call < status_call.start() < compute_call

        # MATLAB's fprintf reads \n in the format as a newline; the line opens
        # with one, so that an example's unfinished line cannot run into it
        line_format = status_call.group(1)
        assert line_format.startswith('\\n')
        for status in (0, 1):
            printed = line_format.replace('\\n', '\n').replace('%d', str(status)).encode()
            match = module.STATUS_LINE.search(printed)
            assert match is not None and match.group(1) == str(status).encode(), printed


#: spinach_fix_path.m, which prints the start line that a MATLAB side is watched for.
SPINACH_FIX_PATH_M = SOURCE / 'scripts' / 'matlab_benchmarks' / 'spinach_fix_path.m'

#: What MATLAB R2025b printed before any example ran, through spinach_fix_path.m and its release shim: the
#: start line is the sixth, printed straight after the shim's. Verbatim but for the repository's own path,
#: which is replaced by a neutral one.
R2025B_START = (
    b'Resetting Matlab path...\n'
    b'Updating Matlab path...\n'
    b'Running startup checks...\n'
    b'Running startup checks...\n'
    b'Spinach refused MATLAB R2025b (R2026a or later required); its release check is answered by '
    b'/opt/spintropy/scripts/matlab_benchmarks/r2025b_shim, and every other startup check passed.\n'
    b'MATLAB_RELEASE R2025b\n'
    b'SPINACH_RELEASE_SHIM 1\n'
)

#: The last lines before COMPUTE_S, verbatim, of a sweep log of kinetics/nonlinear/diels_alder_spec, from a
#: run_example.m that printed no status line. The example failed; MATLAB then idled to its timeout.
DIELS_ALDER_SPEC_END = (
    b'[..._isolated > run > diels_alder_spec > relaxation ]  final relaxation superoperator density 0.50453%, '
    b'nnz(R)=27434790, sparsity 1\n'
    b'[..._isolated > run > diels_alder_spec > relaxation ]  memory footprint of the relaxation superoperator: '
    b'0.61376 GB\n'
    b'Error using gpuArray\n'
    b'Unable to find a supported GPU device.\n'
    b'\n'
    b'Error in diels_alder_spec (line 195)\n'
    b'parfor n=0:8 %#ok<*PFBNS>\n'
    b'^^^^^^^^^^^^^^\n'
    b'Error in run (line 112)\n'
    b"evalin('caller', strcat(scriptStem, ';'));\n"
    b'^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n'
    b'Error in run_example>run_isolated (line 166)\n'
    b'run(example_path);\n'
    b'^^^^^^^^^^^^^^^^^^\n'
    b'Error in run_example (line 126)\n'
    b'    run_isolated(example_path);\n'
    b'    ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n'
    b'COMPUTE_S 264.152\n'
)

#: The same for nmr_solids/fslghetcor_mas_gly, whose MATLAB ran on for hours past COMPUTE_S. MATLAB
#: writes a warning between backspaces. The log holds no error report, so the example passed.
FSLGHETCOR_MAS_GLY_END = (
    b'[...> run > fslghetcor_mas_gly > plot_2d > defaults ]  parameters.axis_units field not set, assuming ppm.\n'
    b'[...n_isolated > run > fslghetcor_mas_gly > plot_2d ]  plotting...\n'
    b'[\x08Warning: Exported image displays axes toolbar. To remove axes toolbar from\n'
    b'image, export again.]\x08 \n'
    b'COMPUTE_S 19186.957\n'
)

#: The status lines as R2025b printed them for run_example.m after a closed line, where the leading
#: newline leaves a blank line.
STATED_FAILURE = b'\nEXAMPLE_EXIT 1\n'
STATED_PASS = b'\nEXAMPLE_EXIT 0\n'

#: Two logs of a test job, from the start lines to where MATLAB hung at exit in a finish.m: an example that left
#: its stdout line open and failed, its stderr report reaching the log first; and one that warned, then passed.
#: The second's open stderr line reached the log only after the kill, and is left out.
OPEN_LINE_FAILS_THEN_HANGS = (
    b'Error using open_line_fails_then_hangs (line 3)\n'
    b'this example fails after leaving its line open\n'
    b'\n'
    b'Error in run (line 112)\n'
    b"evalin('caller', strcat(scriptStem, ';'));\n"
    b'^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n'
    b'Error in run_example>run_isolated (line 180)\n'
    b'run(example_path);\n'
    b'^^^^^^^^^^^^^^^^^\n'
    b'Error in run_example (line 130)\n'
    b'    run_isolated(example_path);\n'
    b'    ^^^^^^^^^^^^^^^^^^^^^^^^^^\n'
    b'an open line, no newline\n'
    b'EXAMPLE_EXIT 1\n'
    b'COMPUTE_S 0.211\n'
    b'FINISH_M_HANGS\n'
)
WARNS_THEN_HANGS = (
    b'[\x08Warning: a warning as the example ends]\x08 \n'
    b'[\x08> In stderr_open_then_hangs (line 2)\n'
    b'In run (line 112)\n'
    b'In run_example>run_isolated (line 180)\n'
    b'In run_example (line 130)]\x08 \n'
    b'\n'
    b'EXAMPLE_EXIT 0\n'
    b'COMPUTE_S 0.281\n'
    b'FINISH_M_HANGS\n'
)


def replay(parts: list[bytes], pause_s: float = 0.0, then: str = f'time.sleep({PAYLOAD_SLEEP_S})\n') -> str:
    """A command that writes each part of a log to stdout in one write, pausing between parts, then hangs."""
    lines = ['import sys, time']
    for index, part in enumerate(parts):
        if index > 0:
            lines.append(f'time.sleep({pause_s})')
        lines += [f'sys.stdout.buffer.write({part!r})', 'sys.stdout.buffer.flush()']
    return '\n'.join(lines) + '\n' + then


def with_status(log_end: bytes, status_line: bytes) -> bytes:
    """A log's end with a status line before its COMPUTE_S line, where run_example.m prints one."""
    compute_at = log_end.index(b'\nCOMPUTE_S ') + 1
    return log_end[:compute_at] + status_line + log_end[compute_at:]


def stdout_format(source: str, key: str) -> str:
    """The format of the one fprintf to stdout in a MATLAB source whose format holds key."""
    formats = [text.replace("''", "'") for text in re.findall(r"fprintf\(\s*1\s*,\s*'((?:[^']|'')*)'", source)]
    holding = [text for text in formats if key in text]
    assert len(holding) == 1, f'{len(holding)} fprintf calls to stdout print {key}: {holding}'
    return holding[0]


def matlab_fprintf(text_format: str, *values: object) -> bytes:
    """What MATLAB's fprintf prints for a format and its values: the \\n escapes, then the conversions."""
    return (text_format.replace('\\n', '\n') % values).encode()


class TestRealMatlabLogs:
    """MATLAB's own output, replayed: a run hung at exit gets the status MATLAB gives the run when it exits."""

    @pytest.mark.parametrize(
        ('printed', 'verdict'),
        [
            (DIELS_ALDER_SPEC_END, NO_VERDICT),
            (FSLGHETCOR_MAS_GLY_END, NO_VERDICT),
            (with_status(DIELS_ALDER_SPEC_END, STATED_FAILURE), 1),
            (with_status(FSLGHETCOR_MAS_GLY_END, STATED_PASS), 0),
            (OPEN_LINE_FAILS_THEN_HANGS, 1),
            (WARNS_THEN_HANGS, 0),
        ],
        ids=[
            'diels_alder_spec-as-logged',
            'fslghetcor_mas_gly-as-logged',
            'diels_alder_spec-stating-its-failure',
            'fslghetcor_mas_gly-stating-its-pass',
            'open-line-fails-then-hangs',
            'warns-then-hangs',
        ],
    )
    def test_a_real_log_hung_at_exit_ends_at_the_grace_with_the_status_matlab_exits_with(
        self, tmp_path: Path, printed: bytes, verdict: int
    ) -> None:
        # A stated status is the one MATLAB exits with when it exits by itself: 1 for a failed example, 0 for a
        # passing one. A log from the run_example.m that stated nothing is no verdict, never a pass
        log = tmp_path / 'example.log'
        finished = run_capped(log, replay([R2025B_START + printed]), ['--timeout', '60', *watch_options(log)])
        assert finished.returncode == verdict, finished.log
        assert finished.elapsed_s < QUICK_S, f'it ran {finished.elapsed_s:.1f}s, so the grace did not end it'

    def test_the_real_start_lines_are_a_start_though_the_start_line_is_not_their_first(self, tmp_path: Path) -> None:
        # Written in one write, so that the start line sits inside what one poll reads, as it can when
        # spinach_fix_path.m prints it straight after the shim's line
        log = tmp_path / 'example.log'
        payload = replay([R2025B_START], then='time.sleep(4)\n')
        finished = run_capped(log, payload, watch_options(log, start_deadline=3))
        assert finished.returncode == 0, finished.log
        assert finished.elapsed_s >= 4


class TestTheMatlabSourcesPrintWhatIsWatchedFor:
    """The lines spinach_fix_path.m and run_example.m print, as MATLAB's fprintf forms them, drive both watchdogs."""

    def test_a_failed_example_hung_at_exit_gets_the_status_run_example_exits_with(self, tmp_path: Path) -> None:
        fix_path_source = SPINACH_FIX_PATH_M.read_text()
        run_example_source = RUN_EXAMPLE_M.read_text()

        # The start line is printed before the example runs
        fix_path_call = run_example_source.index('spinach_fix_path();')
        assert fix_path_call < run_example_source.index('run_isolated(example_path);')

        # The three lines, from the formats the two files give fprintf on stdout
        release_line = matlab_fprintf(stdout_format(fix_path_source, 'MATLAB_RELEASE'), 'R2025b')
        status_line = matlab_fprintf(stdout_format(run_example_source, 'EXAMPLE_EXIT'), 1)
        compute_line = matlab_fprintf(stdout_format(run_example_source, 'COMPUTE_S'), 264.152)

        # The start line alone past the start deadline; then a failed example's last line, left open,
        # the status line and COMPUTE_S; then a MATLAB that does not exit
        log = tmp_path / 'example.log'
        parts = [release_line, b'an open line, no newline' + status_line + compute_line]
        finished = run_capped(log, replay(parts, pause_s=4), ['--timeout', '60', *watch_options(log, start_deadline=3)])

        # run_example.m exits 1 for a failed example, and the watchdog's verdict is the same
        assert finished.returncode == 1, finished.log
        assert finished.elapsed_s < QUICK_S, f'it ran {finished.elapsed_s:.1f}s, so the grace did not end it'
