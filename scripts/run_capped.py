"""Run a command under a summed-process-tree memory ceiling, and report its peak.

Two jobs, because they are the same measurement:

    peak   the SUMMED resident memory of the whole process tree, sampled
    cap    kill the tree if that sum crosses a ceiling

    .venv/bin/python scripts/run_capped.py --limit-gb 12 --peak-file tmp/x.rss \\
        -- matlab -batch "..."

Exit status is the command's own, except 137 for a kill on the ceiling and
124 for a timeout, matching what `timeout` reports. With the watchdogs below
it is also NO_VERDICT (75) for a command that never started, and the status a
command stated for one killed because it did not exit.

WHY THIS EXISTS
---------------
Spinach's create.m calls `parpool(c, ncores-1)` explicitly, so one example
can be dozens of MATLAB processes. `/usr/bin/time -f %M`, and the equivalent
`getrusage(RUSAGE_CHILDREN).ru_maxrss`, report the MAXIMUM ru_maxrss over
descendants, never the SUM: thirty-one workers of 1.4 GB each are reported as
1.4 GB.

So a maximum-over-children metric cannot answer "how much memory does this
example need", and no ceiling built on it can hold. Sampling the summed tree
is the cheapest thing that answers the actual question, which is why this
file is a MEASUREMENT tool and not only a limiter.

WHAT THIS DOES NOT DO
---------------------
Sampling misses a spike shorter than the interval, so `peak` is a LOWER
BOUND -- generous headroom is still required, and the reported number is
labelled accordingly by the callers. A cgroup limit would be exact and
enforced by the kernel; this is the portable version that needs no
privileges and no systemd delegation, and it is a backstop, not a substitute
for not over-subscribing in the first place.

RSS also double-counts shared pages across processes, so for N MATLABs
sharing text and libraries the sum OVERSTATES the true footprint. Erring
high is the correct direction for a ceiling, and the caller is told the
metric is summed RSS rather than PSS. Reading smaps_rollup for PSS would be
exact but costs a syscall per process per sample; on a 700-process tree that
is not free, and the whole point is not to add load.

WHERE IT LOOKS: --scan proc | cgroup
------------------------------------
`proc` (the default) reads every pid in /proc each sample. That is the only
choice when the command runs in a cgroup other than this process's, as it
does inside a systemd scope started below this process.

`cgroup` reads only the pids in THIS process's own cgroup v2, and is for the
case where this process and the command share one: inside a SLURM job step,
where runner_guards.sh's srun backend starts this script as the step's
payload. There the sampler's own CPU is charged to the step whose CPU time
is the measurement, so the scan must cost next to nothing, and a scan of
this cgroup alone costs a small fraction of a scan of /proc.

In `cgroup` mode the ceiling has a second trigger: ANY SWAP in this cgroup.
A SLURM step's memory limit caps RAM but not swap where memory.swap.max is
`max`, so an example that outgrows its budget does not die at the ceiling
-- it swaps, slowly, and finishes. A systemd scope with MemorySwapMax=0 kills
such an example at the ceiling, and it is recorded CAPPED. Killing at the
first swapped page keeps that meaning.

Inside a SLURM job the swap must ALSO come with a limit event of the job's
own: a `max`, `high` or `oom` count in the job cgroup's memory.events (which
are hierarchical, so they include the step's), above the count when this
process started. On a node shared with other jobs, node-wide reclaim can swap
the pages of a job that never reached its limit. Swap without such an event
is that reclaim, reported once and not a ceiling. Outside a SLURM job cgroup
there is no such count, and any swap is the ceiling.

The swap kill names the cgroup's own RAM limit, the smallest memory.max of the
cgroup and its ancestors: in a one-off job that is the job's memory, which
--limit-gb, set to twice it, is not. The kill on summed RSS names --limit-gb,
because that is the limit it enforces.

THE WATCHDOGS: --watch-file, --start-pattern, --done-pattern
------------------------------------------------------------
Two hangs of a MATLAB side show only in the command's output:

* MATLAB never starts. It prints nothing, not even the MATLAB_RELEASE line
  that spinach_fix_path.m prints before any example runs, and holds its
  cores until its cap. --start-pattern with --start-deadline kills a command
  that has printed no line matching the pattern by the deadline, counted from
  its start, and exits NO_VERDICT.
* MATLAB never exits. It prints run_example.m's COMPUTE_S line, which comes
  after the example, its captures and its figures, and then does not exit,
  idling to its cap, to be booked TIMEOUT with its captures withheld.
  --done-pattern with --exit-grace kills a command still running that many
  seconds after a line matching the pattern, and exits with the status the
  command stated on an `EXAMPLE_EXIT <status>` line before that line
  (run_example.m prints one). A timeout that comes first does the same, since
  the command finished inside its budget and only its exit is late. A done
  line with no stated status before it is no verdict: NO_VERDICT.

Both read --watch-file, the file the command's output goes to: a job script's
log, which srun writes on the step's own node. Only what is written after this
process opens it counts, and only whole lines. The patterns are Python regular
expressions, matched against each line (re.MULTILINE), so '^COMPUTE_S ' needs
the line to begin with it. A command that exits by itself keeps its own exit
status, whatever it printed.

Choosing the two numbers: over the 723 MATLAB attempts of a whole sweep that
passed with a COMPUTE_S, wall time less COMPUTE_S, which is start-up and exit
together, was 32.4 to 237.3 s, with a median of 62.0 s. A start deadline of
600 s is 2.5 times the longest of them, and an exit grace of 300 s still
exceeds it. A kill at the end of the grace loses nothing, since everything a
run keeps is written before COMPUTE_S. A start deadline too short does cost
something: a MATLAB that was starting slowly gets no verdict.

NO_VERDICT is 75, EX_TEMPFAIL in sysexits.h: the command never got as far as a
verdict, and running it again may. A caller must not book it as the command's
own failure.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import BinaryIO

PAGE_KB = os.sysconf('SC_PAGE_SIZE') // 1024
PROC = '/proc'

# No verdict: the command never printed its start line, or printed its done
# line without stating a status (see THE WATCHDOGS in the module docstring)
NO_VERDICT = 75

# The line on which a watched command states its verdict, before its done line:
# scripts/matlab_benchmarks/run_example.m prints EXAMPLE_EXIT 0 or EXAMPLE_EXIT 1
STATUS_LINE = re.compile(rb'^EXAMPLE_EXIT ([0-9]{1,3})$', re.MULTILINE)

# How long a tree asked to stop may take before it is killed
TERM_GRACE_S = 10


def read_stat(pid: int) -> tuple[int, int, int] | None:
    """(ppid, pgid, rss_kb) for one pid, or None if it has already gone.

    Parsed from /proc/<pid>/stat. The comm field is in parentheses and may
    itself contain spaces and parentheses, so the split is anchored on the
    LAST ')' rather than the first -- a process called "foo) bar(" is legal
    and would otherwise shift every field after it.
    """
    try:
        with open(f'{PROC}/{pid}/stat', 'rb') as handle:
            data = handle.read().decode('utf-8', 'replace')
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None

    close = data.rfind(')')
    if close < 0:
        return None
    fields = data[close + 2 :].split()
    if len(fields) < 22:
        return None
    try:
        # After comm, fields are 1-based from `state`: ppid is 2nd, pgrp 3rd,
        # rss 22nd (in pages).
        ppid = int(fields[1])
        pgid = int(fields[2])
        rss_pages = int(fields[21])
    except ValueError:
        return None
    return ppid, pgid, rss_pages * PAGE_KB


def own_cgroup_procs() -> str:
    """The cgroup.procs file of this process's own cgroup v2.

    Raises SystemExit when there is none, because --scan cgroup on a box
    without cgroup v2 cannot do what it was asked, and falling back to a full
    /proc scan would quietly change what the sampler costs and charges.
    """
    try:
        with open('/proc/self/cgroup') as handle:
            for line in handle:
                hierarchy, _, path = line.rstrip('\n').split(':', 2)
                if hierarchy == '0':
                    procs = f'/sys/fs/cgroup{path}/cgroup.procs'
                    if os.access(procs, os.R_OK):
                        return procs
    except OSError:
        pass
    raise SystemExit('run_capped: --scan cgroup needs a readable cgroup v2 cgroup.procs for this process')


def swap_bytes(procs_file: str) -> int:
    """Bytes of this cgroup's memory currently in swap, from memory.swap.current.

    Zero when the file is unreadable: a kernel without swap accounting cannot
    swap a cgroup's memory out from under its limit in the first place.
    """
    try:
        with open(procs_file.replace('cgroup.procs', 'memory.swap.current')) as handle:
            return int(handle.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def job_limit_events(procs_file: str) -> int | None:
    """Times a memory limit of the enclosing SLURM job was reached, or None.

    The sum of `max`, `high` and `oom` in memory.events of the nearest
    ancestor cgroup named job_<id>. The counts are hierarchical, so they include
    the limit of the step this process runs in. None when no job cgroup
    encloses this one, or its file cannot be read.
    """
    directory = os.path.dirname(procs_file)
    while directory not in ('', '/', '/sys/fs/cgroup'):
        if os.path.basename(directory).startswith('job_'):
            try:
                with open(os.path.join(directory, 'memory.events')) as handle:
                    counts = dict(line.split() for line in handle if line.strip())
                return sum(int(counts.get(key, 0)) for key in ('max', 'high', 'oom'))
            except (OSError, ValueError):
                return None
        directory = os.path.dirname(directory)
    return None


def cgroup_memory_max(procs_file: str) -> int | None:
    """The RAM limit in bytes that holds the cgroup of procs_file, or None.

    The smallest memory.max of the cgroup and its ancestors that is a number
    and not 'max'. A SLURM job's processes live in a task_<n> cgroup whose own
    memory.max reads 'max', below the user/ cgroup of their step and the
    job_<id> cgroup that carry the limits. None when no file in the chain sets
    a limit, or none can be read.
    """
    limits = []
    directory = os.path.dirname(procs_file)
    while directory not in ('', '/', '/sys/fs/cgroup'):
        try:
            with open(os.path.join(directory, 'memory.max')) as handle:
                value = handle.read().strip()
        except OSError:
            value = ''
        if value.isdigit():
            limits.append(int(value))
        directory = os.path.dirname(directory)
    return min(limits) if limits else None


@dataclass
class OutputWatch:
    """The lines a command has written to its log, read as they arrive.

    Each poll reads what was added since the last one, from where the file
    ended when it was opened. A line is read only once its newline has
    arrived, so a line still being written is never matched in part.
    """

    #: The log, opened before the command starts; None once nothing is left to watch for
    handle: BinaryIO | None
    #: The start line, or None when it is not watched for
    start: re.Pattern[bytes] | None
    #: The done line, or None when it is not watched for
    done: re.Pattern[bytes] | None
    #: What has been read after the last newline
    partial: bytes = b''
    #: Whether a line matching start has been read
    started: bool = False
    #: When a line matching done was read, on the monotonic clock
    done_at: float | None = None
    #: The status the command last stated before its done line
    status: int | None = None

    def poll(self, now: float) -> None:
        """Read the lines written since the last poll, and note what they show."""
        if self.handle is None:
            return
        self.partial += self.handle.read()

        # Whole lines only; the rest waits for its newline
        cut = self.partial.rfind(b'\n') + 1
        if cut == 0:
            return
        lines = self.partial[:cut]
        self.partial = self.partial[cut:]

        # The start line, until one is seen
        if self.start is not None and not self.started and self.start.search(lines):
            self.started = True

        # The done line, and the last status stated before it
        if self.done is not None and self.done_at is None:
            done_match = self.done.search(lines)
            end = done_match.start() if done_match is not None else len(lines)
            for status_match in STATUS_LINE.finditer(lines, 0, end):
                self.status = int(status_match.group(1))
            if done_match is not None:
                self.done_at = now

        # Nothing left to watch for, so nothing more to read
        if (self.start is None or self.started) and (self.done is None or self.done_at is not None):
            self.close()

    def close(self) -> None:
        """Stop reading the log."""
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def tree_rss_kb(root_pid: int, root_pgid: int, procs_file: str | None = None) -> tuple[int, int]:
    """(summed RSS in kB, process count) for the tree under root_pid.

    Membership is by EITHER descent from root_pid OR process-group id. Both
    are needed: MATLAB's pool workers stay in the group but can be
    re-parented to init when their intermediate parent exits, which drops
    them out of a pure descent walk; and a child that calls setsid() leaves
    the group but stays a descendant. Counting the union is what makes the
    measurement hold up against a process tree that is actively rearranging
    itself.

    The candidates are every pid in /proc, or, given `procs_file`, only the
    pids that cgroup.procs file lists (see --scan in the module docstring).
    """
    try:
        if procs_file is None:
            pids = [int(name) for name in os.listdir(PROC) if name.isdigit()]
        else:
            with open(procs_file) as handle:
                pids = [int(line) for line in handle if line.strip()]
    except OSError:
        return 0, 0

    info = {}
    for pid in pids:
        stat = read_stat(pid)
        if stat is not None:
            info[pid] = stat

    members = set()
    for pid, (_, pgid, _) in info.items():
        if pgid == root_pgid:
            members.add(pid)

    # Walk up from every process; anything reaching root_pid is a descendant.
    for pid in info:
        seen = set()
        cursor = pid
        while cursor > 1 and cursor not in seen:
            seen.add(cursor)
            if cursor == root_pid:
                members |= seen
                break
            entry = info.get(cursor)
            if entry is None:
                break
            cursor = entry[0]

    total = sum(info[pid][2] for pid in members if pid in info)
    return total, len(members)


def kill_tree(pgid: int, sig: int) -> None:
    """Send a signal to the process group, ignoring one that has gone or is not ours."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def terminate_tree(child: subprocess.Popen[bytes], pgid: int) -> None:
    """Ask the tree to stop, then kill it if it has not within TERM_GRACE_S."""
    kill_tree(pgid, signal.SIGTERM)
    try:
        child.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        kill_tree(pgid, signal.SIGKILL)
        child.wait()


def watch_patterns(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[re.Pattern[bytes] | None, re.Pattern[bytes] | None]:
    """The start and done patterns, compiled, after refusing any misuse of the watch options.

    Each refusal is parser.error, exit 2, before the command is started.
    """
    # Each pattern comes with its time, and either needs the file to read
    if (args.start_pattern is None) != (args.start_deadline is None):
        parser.error('--start-pattern and --start-deadline go together')
    if (args.done_pattern is None) != (args.exit_grace is None):
        parser.error('--done-pattern and --exit-grace go together')
    watched = args.start_pattern is not None or args.done_pattern is not None
    if watched and args.watch_file is None:
        parser.error('--start-pattern and --done-pattern read --watch-file, which is not given')
    if args.watch_file is not None and not watched:
        parser.error('--watch-file is read only for --start-pattern or --done-pattern, and neither is given')

    # The file must already be the command's output, or nothing could ever match
    if args.watch_file is not None and not os.path.isfile(args.watch_file):
        parser.error(f'--watch-file {args.watch_file}: no such file, so the command output cannot be going there')

    # The times are positive, and each pattern is a regular expression that is not empty
    for option, seconds in (('--start-deadline', args.start_deadline), ('--exit-grace', args.exit_grace)):
        if seconds is not None and not seconds > 0:
            parser.error(f'{option} must be a positive number of seconds, not {seconds}')
    compiled: list[re.Pattern[bytes] | None] = []
    for option, pattern in (('--start-pattern', args.start_pattern), ('--done-pattern', args.done_pattern)):
        if pattern is None:
            compiled.append(None)
            continue
        if pattern == '':
            parser.error(f'{option} is empty, and would match any line')
        try:
            compiled.append(re.compile(pattern.encode(), re.MULTILINE))
        except re.error as err:
            parser.error(f'{option} {pattern!r} is not a regular expression: {err}')
    return compiled[0], compiled[1]


def main() -> int:
    """Run the command under the ceiling and the watchdogs, and return its verdict as an exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit-gb', type=float, default=0.0, help='kill the tree above this summed RSS; 0 disables')
    parser.add_argument('--timeout', type=float, default=0.0, help='seconds; 0 disables')
    parser.add_argument('--interval', type=float, default=0.25, help='sampling interval, seconds')
    parser.add_argument('--peak-file', help='write "<peak_kb> <peak_procs>" here')
    parser.add_argument(
        '--started-file',
        help="write the command's pid here as soon as it has started; with no --peak-file beside it, the caller knows "
        'the command ran and this process was killed from outside, where neither file means it never started',
    )
    parser.add_argument(
        '--scan',
        choices=('proc', 'cgroup'),
        default='proc',
        help="candidate pids: all of /proc, or only this process's own cgroup (see the docstring)",
    )
    parser.add_argument(
        '--watch-file',
        help="the file the command's output goes to, read for --start-pattern and --done-pattern (see THE WATCHDOGS)",
    )
    parser.add_argument(
        '--start-pattern',
        help='a regular expression; a command with no line matching it after --start-deadline is killed, no verdict',
    )
    parser.add_argument('--start-deadline', type=float, help='seconds from the start for --start-pattern to match')
    parser.add_argument(
        '--done-pattern',
        help='a regular expression; a command still running --exit-grace after a line matching it is killed, and '
        'the status it stated on an EXAMPLE_EXIT line before that line is the verdict',
    )
    parser.add_argument(
        '--exit-grace', type=float, help='seconds after the --done-pattern line for the command to exit'
    )
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command[1:] if args.command and args.command[0] == '--' else args.command
    if not command:
        parser.error('no command given; put it after --')
    start_pattern, done_pattern = watch_patterns(parser, args)
    procs_file = own_cgroup_procs() if args.scan == 'cgroup' else None
    # The job's limit events so far, read before the example starts, so that
    # only one reached from here on counts (see --scan in the module docstring)
    events_at_start = job_limit_events(procs_file) if procs_file is not None else None

    # The command's log, opened at its end before the command starts, so that
    # only what the command writes is read (see THE WATCHDOGS in the docstring)
    watch = None
    if args.watch_file is not None:
        log_handle = open(args.watch_file, 'rb')
        log_handle.seek(0, os.SEEK_END)
        watch = OutputWatch(log_handle, start_pattern, done_pattern)

    # Its own session, so the whole tree can be signalled as a unit and a
    # runaway cannot outlive the harness that started it.
    child = subprocess.Popen(command, start_new_session=True)
    # The example has started: only now, so that a command that cannot be
    # started at all (a missing binary, a fork refused) leaves no marker and
    # reads as a launch failure rather than as an example killed part-way.
    if args.started_file:
        with open(args.started_file, 'w') as handle:
            handle.write(f'{child.pid}\n')
    pgid = os.getpgid(child.pid)

    peak_kb = 0
    peak_procs = 0
    started = time.monotonic()
    verdict = 0
    reclaim_noted = False

    try:
        while True:
            code = child.poll()
            total_kb, procs = tree_rss_kb(child.pid, pgid, procs_file)
            if total_kb > peak_kb:
                peak_kb, peak_procs = total_kb, procs
            if code is not None:
                verdict = code
                break

            # The RAM ceiling as the kernel sees it: swap, and inside a SLURM job
            # a limit event of the job's own since this process started (see
            # --scan in the module docstring)
            swapped = swap_bytes(procs_file) if procs_file is not None else 0
            if args.limit_gb > 0 and swapped > 0 and procs_file is not None:
                events_now = job_limit_events(procs_file)
                if events_at_start is not None and events_now is not None and events_now <= events_at_start:
                    if not reclaim_noted:
                        print(
                            f'run_capped: {swapped / 1048576:.1f} MB swapped out with no limit event of '
                            f'this job -- node-wide reclaim, not the ceiling; running on',
                            file=sys.stderr,
                        )
                        reclaim_noted = True
                    swapped = 0
            # The ceiling the swap shows is the cgroup's own RAM limit, never
            # the summed-RSS limit, which a caller may set above it
            if args.limit_gb > 0 and swapped > 0:
                ram_bytes = cgroup_memory_max(procs_file) if procs_file is not None else None
                ram_limit = f'{ram_bytes / 2**30:.1f} GiB' if ram_bytes is not None else 'unreadable'
                print(
                    f'run_capped: {swapped / 1048576:.1f} MB swapped out -- the cgroup reached its RAM '
                    f'limit (memory.max: {ram_limit}) -- killing',
                    file=sys.stderr,
                )
                kill_tree(pgid, signal.SIGKILL)
                child.wait()
                verdict = 137
                break

            if args.limit_gb > 0 and total_kb > args.limit_gb * 1024 * 1024:
                print(
                    f'run_capped: tree hit {total_kb / 1048576:.1f} GB across {procs} '
                    f'processes, over the {args.limit_gb:.1f} GB summed-RSS limit (--limit-gb) -- killing',
                    file=sys.stderr,
                )
                kill_tree(pgid, signal.SIGKILL)
                child.wait()
                verdict = 137
                break

            now = time.monotonic()
            timed_out = args.timeout > 0 and now - started > args.timeout
            if watch is not None:
                watch.poll(now)

            # The start watchdog: no start line by the deadline is no verdict
            if watch is not None and watch.start is not None and not watch.started:
                if now - started >= args.start_deadline:
                    print(
                        f'run_capped: no line matching {args.start_pattern!r} in {args.watch_file} within '
                        f'{args.start_deadline:.0f}s of the start -- killing, no verdict (exit {NO_VERDICT})',
                        file=sys.stderr,
                    )
                    terminate_tree(child, pgid)
                    verdict = NO_VERDICT
                    break

            # The exit watchdog: once the done line is read, the verdict is the
            # status stated before it, at the end of the grace or at the
            # timeout, whichever comes first
            if watch is not None and watch.done_at is not None:
                if timed_out or now - watch.done_at >= args.exit_grace:
                    if timed_out:
                        when = f'by the timeout of {args.timeout:.0f}s, after'
                    else:
                        when = f'{args.exit_grace:.0f}s after'
                    stated = watch.status
                    if stated is not None and stated <= 255:
                        outcome = f'its stated status, {stated}, is the verdict'
                        verdict = stated
                    else:
                        outcome = f'it stated no status of 0 to 255 before that line, so no verdict (exit {NO_VERDICT})'
                        verdict = NO_VERDICT
                    print(
                        f'run_capped: the command has not exited {when} the line matching {args.done_pattern!r} '
                        f'-- killing; {outcome}',
                        file=sys.stderr,
                    )
                    terminate_tree(child, pgid)
                    break

            if timed_out:
                print(f'run_capped: timeout after {args.timeout:.0f}s -- killing', file=sys.stderr)
                terminate_tree(child, pgid)
                verdict = 124
                break

            time.sleep(args.interval)
    finally:
        # Nothing survives this call. A pool worker orphaned by a killed
        # client would otherwise sit holding gigabytes with no one left to
        # reap it, which is its own way of filling a shared box.
        kill_tree(pgid, signal.SIGKILL)
        if watch is not None:
            watch.close()
        if args.peak_file:
            with open(args.peak_file, 'w') as handle:
                handle.write(f'{peak_kb} {peak_procs}\n')

    return verdict


if __name__ == '__main__':
    sys.exit(main())
