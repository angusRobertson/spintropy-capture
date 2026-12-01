#!/bin/bash
# Run a command and report its cgroup's EXACT peak memory and process count.
#
# Meant to be the payload of a container made for ONE example, so that the
# cgroup it reads is that example's and nothing else's. Two such containers
# exist, chosen by runner_guards.sh's backend:
#
#   scope   a systemd user scope (a workstation with no scheduler):
#             systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
#                 bash scripts/scope_exec.sh matlab -batch "..."
#   srun    a SLURM job step (COSMOS), whose cgroup SLURM creates and caps:
#             srun --exact -n1 -c1 --mem=8G bash scripts/scope_exec.sh ...
#
# Writes "<peak_kb> <peak_procs> <cpu_usec> <oom_kills> <job_events>" to
# $SCOPE_STATS_FILE if that is set, and echoes the same to stdout as
# SCOPE_PEAK_KB / SCOPE_PIDS_PEAK / SCOPE_CPU_USEC / SCOPE_OOM_KILLS /
# SCOPE_JOB_LIMIT_EVENTS lines. <job_events> is the number of memory limit
# events of the enclosing SLURM job while the command ran (job_limit_events
# below), and "-" outside a job cgroup, where there is no such count.
#
# AN OOM KILL AT THE CEILING MAKES THIS SCRIPT EXIT 137. When the kernel
# enforces a ceiling it kills the LARGEST process in the cgroup, and that need
# not be the command itself: a MATLAB pool worker can die while the client
# reports an ordinary error, or the command can die by SIGKILL and reach its
# caller as some other exit status. memory.events counts every such kill, so
# the verdict is taken from there rather than guessed from an exit code. Inside
# a SLURM job the kill must come with a limit event of the job's own, as swap
# must (below): a kill without one is the node's OOM killer, not this job's
# ceiling, and the command's own status stands.
#
# WHERE THE 137 ARRIVES. In a systemd scope the status reaches run_capped.py,
# and through it the runner, which records CAPPED. Under srun it does not:
# slurmstepd sees the same kill in the step's cgroup, records the step
# OUT_OF_MEMORY, and srun exits 1 whatever this script returned. So under
# srun the verdict is read from the stats file instead, by guards_exec
# (runner_guards.sh). If the kernel's victim is this script's own bash, no
# stats file is left, and srun's 1 stands (not measured).
#
# WHY THIS IS BETTER THAN SAMPLING
# scripts/run_capped.py samples the summed RSS of the process tree every
# 0.25 s, because /usr/bin/time -f %M reports the MAXIMUM ru_maxrss over
# descendants rather than the SUM, which understates a tree of many
# processes.
#
# Sampling fixed the direction but not the precision. The kernel already
# tracks this exactly, and cgroup v2 exposes it:
#
#   memory.peak   exact high-water mark, and it charges each page to the
#                 cgroup that FIRST touched it -- so unlike summed RSS it
#                 does not count shared text N times over.
#   pids.peak     reported here for completeness, but the CALLER MUST NOT
#                 read it as a process count. The pids controller counts
#                 TASKS, threads included, and MATLAB is heavily threaded.
#                 guards_collect (runner_guards.sh) deliberately takes
#                 its process count from run_capped.py's tree walk instead.
#   cpu.stat      usage_usec, the CPU time the whole tree actually burned.
#                 This is what makes a run time comparable ACROSS MODES: a
#                 wall time is only meaningful beside the number of cores the
#                 example was given, and one example measured on 28 cores and
#                 another on 1 cannot be tiered off the same column. CPU time
#                 is what the example COST, whatever it was run on.
#
#                 Charged to the cgroup, so it covers every thread and every
#                 child, and it survives their exit for the same reason
#                 memory.peak does.
#
# Falls back silently to nothing if the counters are unreadable -- the caller
# still has run_capped.py's sampled figure, which is a lower bound but never
# absent.

# READ WHOLE BEFORE ANY OF IT RUNS. bash reads a script as it executes it, so
# rewriting this file while a run is using it -- in place, as a Python
# write_text does -- makes that run read the new text at its old offset. A
# compound command is parsed in full before it runs, so everything from here to
# the closing brace at the end of the file is in memory first, and no edit
# reaches a running copy.
{
CG_REL=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null)
CG="/sys/fs/cgroup${CG_REL}"

# job_limit_events -> the times a memory limit of the enclosing SLURM job was
# reached: max + high + oom in memory.events of the nearest ancestor cgroup named
# job_<id>, whose counts are hierarchical and so include this step's limit.
# Nothing when no job cgroup encloses this one (a systemd scope, a plain run).
job_limit_events() {
    local dir="$CG"
    while [ -n "$dir" ] && [ "$dir" != "/sys/fs/cgroup" ]; do
        case "${dir##*/}" in
            job_*)
                awk '$1=="max" || $1=="high" || $1=="oom" { s += $2 } END { print s + 0 }' \
                    "$dir/memory.events" 2>/dev/null
                return
                ;;
        esac
        dir="${dir%/*}"
    done
}
# Read before the payload starts, so that only a limit reached by it counts
events_before=$(job_limit_events)

"$@"
rc=$?

# Read AFTER the payload exits: memory.peak is a high-water mark and survives
# the processes that caused it, which is the whole reason it can be read from
# here rather than sampled from outside.
peak_bytes=$(cat "$CG/memory.peak" 2>/dev/null || echo 0)
pids_peak=$(cat "$CG/pids.peak" 2>/dev/null || echo 0)
peak_kb=$(( peak_bytes / 1024 ))

# usage_usec is user+system for the whole subtree. Zero if the cpu controller
# is not delegated, which is a legitimate configuration -- reported as 0 and
# rendered as "unknown" upstream rather than as "this example used no CPU".
cpu_usec=$(awk '$1=="usage_usec"{print $2}' "$CG/cpu.stat" 2>/dev/null)
cpu_usec="${cpu_usec:-0}"

# The job's limit events while the payload ran, the stats file's fifth field:
# "-" outside a job cgroup, where there is no count to read
events_after=$(job_limit_events)
job_events="-"
if [ -n "$events_before" ] && [ -n "$events_after" ]; then
    job_events=$(( events_after - events_before ))
fi

# Processes in this cgroup killed by the OOM killer, whichever killed them: a
# limit of this job, or the node's own OOM killer when the node runs out first,
# which only the job's limit events tell apart. Outside a job cgroup every kill
# is the ceiling.
oom_kills=$(awk '$1=="oom_kill"{print $2}' "$CG/memory.events" 2>/dev/null)
oom_kills="${oom_kills:-0}"
if [ "$oom_kills" -gt 0 ]; then
    if [ "$job_events" = "-" ]; then
        echo "scope_exec: the kernel OOM-killed $oom_kills process(es) in this cgroup, at its memory ceiling" >&2
        rc=137
    elif [ "$job_events" -gt 0 ]; then
        echo "scope_exec: the kernel OOM-killed $oom_kills process(es) in this cgroup, after $job_events limit event(s) of this job -- its memory ceiling" >&2
        rc=137
    else
        echo "scope_exec: the kernel OOM-killed $oom_kills process(es) in this cgroup with no limit event of this job -- the node ran out of memory, not this job's ceiling" >&2
    fi
fi

# Swap is the ceiling's other face. A SLURM step caps RAM and not swap, so an
# example past its budget swaps instead of dying (run_capped.py's docstring
# has the measurement), and the row says CAPPED whether or not the example went
# on to finish. Inside a SLURM job the swap must come with a limit event of the
# job's own since the payload started: on a shared node, node-wide reclaim
# swaps a job that never reached its limit (run_capped.py's docstring has that
# measurement too). Outside a job cgroup any swap is the ceiling.
swap_peak=$(cat "$CG/memory.swap.peak" 2>/dev/null || echo 0)
if [ "${swap_peak:-0}" -gt 0 ]; then
    if [ "$job_events" != "-" ] && [ "$job_events" -le 0 ]; then
        echo "scope_exec: $(( swap_peak / 1048576 )) MB of this cgroup went to swap with no limit event of this job -- node-wide reclaim, not the ceiling" >&2
    else
        echo "scope_exec: $(( swap_peak / 1048576 )) MB of this cgroup went to swap -- the RAM ceiling was reached" >&2
        rc=137
    fi
fi

if [ "$peak_kb" -gt 0 ]; then
    echo "SCOPE_PEAK_KB $peak_kb"
    echo "SCOPE_PIDS_PEAK $pids_peak"
    echo "SCOPE_CPU_USEC $cpu_usec"
    echo "SCOPE_OOM_KILLS $oom_kills"
    echo "SCOPE_JOB_LIMIT_EVENTS $job_events"
    if [ -n "$SCOPE_STATS_FILE" ]; then
        echo "$peak_kb $pids_peak $cpu_usec $oom_kills $job_events" > "$SCOPE_STATS_FILE"
    fi
fi

exit $rc
exit
}
