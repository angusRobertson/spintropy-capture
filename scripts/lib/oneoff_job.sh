#!/bin/bash
# What scripts/submit/slurm/oneoff.sbatch reads from its allocation and from an
# example's log, and how it keeps the log, as functions a test can drive on
# fixture logs (test_oneoff_sbatch.py). Sourced by that job script; sourcing it
# defines the functions below, sets ONEOFF_LOG_CAP_BYTES, and runs nothing.
#
# THE GPU ARM. A sweep started with --device gpu runs each job on a GPU node,
# and the seven oneoff_gpu_ functions are that job's: the card it can see
# (oneoff_gpu_name), a sampler of the card that runs beside the example's step
# (oneoff_gpu_sampler_start and _stop) and what its samples add up to
# (oneoff_gpu_summary, which reads a file, so a test feeds it a fixture), and
# what a Python side's log says of the GPU (oneoff_gpu_backend,
# oneoff_gpu_line, and oneoff_gpu_device, which is field 13 of its row). A job
# of a CPU sweep calls none of them.
#
# THE NODE. Every job, of either device, writes the node's CPU model and kernel
# into its fragment (oneoff_cpu_model, oneoff_kernel), "-" when it cannot read
# one.
#
# THE POOL. Every job, of either device and either side, writes into its
# fragment how many parallel pools its run opened and the seconds their
# openings took together (oneoff_pool_summary, which reads the log's
# SPINTROPY_POOL_OPEN_S lines). Only a MATLAB side prints those lines so far
# (scripts/submit/slurm/oneoff.sbatch says why).
#
# THE LOG IS READ FROM ITS FILE, NEVER FROM A SHELL VARIABLE. A whole log held
# in one (`OUTPUT=$(cat "$LOG")`) and piped through `echo "$OUTPUT"` into grep
# fails two ways:
#
# * bash builds "$OUTPUT" at twice its size in a C int, so above a log of
#   1,073,741,760 bytes the script dies, and with it COMPUTE_S, a MATLAB side's
#   release and a non-PASS side's row.
# * Under `set -o pipefail`, `echo "$OUTPUT" | grep -q` fails whenever grep
#   exits at its first match before echo has written the whole log, since echo
#   then takes SIGPIPE writing the rest. A log larger than the pipe's buffer
#   leaves echo writing when an early match ends grep, and a smaller log is a
#   race between the two.
#
# Each function below reads the file with grep, head, tail or cat, which stream
# it, and none holds a whole log in the shell or pipes one anywhere.

# The most of one attempt's log that is kept: its first and its last half of
# this many bytes, with a line between saying how much was left out. 1 MiB.
# A sweep of the corpus keeps one file per attempt, about 1,500 to 2,000, so at
# most about 2 GiB and 2,000 files a sweep, which a home directory's quota
# holds: on COSMOS that is 100 GB and 409,600 files. Of the 258 error files one
# sweep kept, uncapped (854.6 MB in all, the largest 204.4 MB), 74 exceed this
# cap, and capped they would hold 101.5 MB in all.
ONEOFF_LOG_CAP_BYTES=1048576


# oneoff_job_mib -> the memory of this job in MiB, the amount its example's step
# is given. SLURM_MEM_PER_NODE for a job submitted with --mem, else
# SLURM_MEM_PER_CPU times SLURM_CPUS_PER_TASK for one submitted with
# --mem-per-cpu, as oneoff.sbatch's own #SBATCH line submits it. Returns 1,
# saying why on stderr, when neither names a positive whole number of MiB: a
# --mem=0, which names no amount, among them.
oneoff_job_mib() {
    local mib=""
    if [ -n "${SLURM_MEM_PER_NODE:-}" ]; then
        mib="$SLURM_MEM_PER_NODE"
    elif [ -n "${SLURM_MEM_PER_CPU:-}" ] && [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
        if [[ "$SLURM_MEM_PER_CPU" =~ ^[0-9]+$ ]] && [[ "$SLURM_CPUS_PER_TASK" =~ ^[0-9]+$ ]]; then
            mib=$((SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK))
        fi
    fi
    if ! [[ "$mib" =~ ^[0-9]+$ ]] || [ "$mib" -le 0 ]; then
        echo "oneoff_job_mib: no memory to give the step: SLURM_MEM_PER_NODE='${SLURM_MEM_PER_NODE:-}'," \
            "SLURM_MEM_PER_CPU='${SLURM_MEM_PER_CPU:-}', SLURM_CPUS_PER_TASK='${SLURM_CPUS_PER_TASK:-}'" >&2
        return 1
    fi
    echo "$mib"
}

# oneoff_compute_s <log> -> the body time on the log's last COMPUTE_S, or "-".
# Matched anywhere on a line, not only at its start: a worker's unterminated
# line runs into the one that follows it, so a COMPUTE_S line can begin after
# such text.
oneoff_compute_s() {
    local found
    found=$(LC_ALL=C grep -aoE 'COMPUTE_S [0-9]+\.[0-9]+' "$1" 2>/dev/null | tail -n 1)
    found="${found#COMPUTE_S }"
    echo "${found:--}"
}

# oneoff_release <log> -> the release MATLAB reported on its last
# MATLAB_RELEASE line, "-" when there is none, and "+shim" after it when the
# log also holds the line SPINACH_RELEASE_SHIM 1 (scripts/matlab_benchmarks/
# spinach_fix_path.m prints both).
oneoff_release() {
    local found
    found=$(LC_ALL=C grep -aE '^MATLAB_RELEASE R[0-9]{4}[ab]$' "$1" 2>/dev/null | tail -n 1)
    found="${found#MATLAB_RELEASE }"
    found="${found:--}"
    if LC_ALL=C grep -aqE '^SPINACH_RELEASE_SHIM 1$' "$1" 2>/dev/null; then
        found="$found+shim"
    fi
    echo "$found"
}

# oneoff_pool_summary <log> -> "<openings> <seconds>": how many parallel pools
# the run opened, and the seconds their openings took together, to three
# decimals. An opening is one SPINTROPY_POOL_OPEN_S=<seconds> in the log, which
# the files of scripts/matlab_benchmarks/pool_timing_shim/ print for each
# MATLAB parpool call. It is matched anywhere on a line, for the
# reason oneoff_compute_s gives, and every one is counted. The seconds are "-"
# when there is none, and when any one's value is not a plain decimal number
# (a line cut short by a kill, or run into by another's text): a sum that left
# one out would read as the whole. A log that does not exist reads "0 -". It
# always returns 0: what a run says of its pool never changes its verdict.
oneoff_pool_summary() {
    LC_ALL=C grep -aoE 'SPINTROPY_POOL_OPEN_S=[^[:space:]]*' "$1" 2>/dev/null | LC_ALL=C awk '
        {
            opens++
            value = substr($0, length("SPINTROPY_POOL_OPEN_S=") + 1)
            if (value ~ /^[0-9]+\.[0-9]+$/) {
                whole++
                total += value
            }
        }
        END {
            if (opens && whole == opens) printf "%d %.3f\n", opens, total
            else printf "%d -\n", opens
        }
    '
    return 0
}

# oneoff_keep_log <log> <destination> -> a copy of the log at <destination>:
# the whole log when it is at most ONEOFF_LOG_CAP_BYTES, else its first and
# last ONEOFF_LOG_CAP_BYTES / 2 bytes with one line between them saying how
# many bytes of how many were left out. A log that does not exist leaves a
# one-line note instead. Written beside <destination>, under a name of this job's
# own, and renamed onto it, so a reader never sees a part of a copy and two jobs
# with one destination never share a temporary file.
oneoff_keep_log() {
    local log="$1" destination="$2" size half
    half=$((ONEOFF_LOG_CAP_BYTES / 2))
    {
        if [ ! -f "$log" ]; then
            echo "oneoff.sbatch: no log at $log"
        else
            size=$(stat -c %s "$log")
            if [ "$size" -le "$ONEOFF_LOG_CAP_BYTES" ]; then
                cat "$log"
            else
                head -c "$half" "$log"
                printf '\n[oneoff.sbatch: %d of the %d bytes of %s left out here; its first and last %d bytes are kept]\n' \
                    "$((size - 2 * half))" "$size" "$log" "$half"
                tail -c "$half" "$log"
            fi
        fi
    } > "$destination.${SLURM_JOB_ID:-$$}.tmp" && mv -f "$destination.${SLURM_JOB_ID:-$$}.tmp" "$destination"
}

# oneoff_src_dirty <repository> -> how many paths under the repository's src/
# `git status` lists as changed, uncommitted or untracked, or "?" when git
# cannot say. oneoff.sbatch passes the repository whose src/ the sweep
# watches: the one oneoff.conf names as SPINTROPY_REPO, or its own.
oneoff_src_dirty() {
    local changed
    if ! changed=$(git -C "$1" --no-optional-locks status --porcelain -- src/ 2>/dev/null); then
        echo "?"
        return
    fi
    if [ -z "$changed" ]; then
        echo 0
    else
        printf '%s\n' "$changed" | wc -l
    fi
}

# oneoff_src_moved <repository> <commit> <dirty> -> 0, saying why on stdout,
# when the repository's src/ is not the src/ of <commit>: <dirty>,
# oneoff_src_dirty's count, is not 0, HEAD's src/ differs from <commit>'s or
# git cannot compare them, or no commit is named. 1 when src/ is exactly
# <commit>'s. This is the test the relay makes before each of its runs
# (oneoff_sweep.py's tree_is_safe), made again when a job starts, since a job
# can start between two relay runs; both ask it of the same repository.
oneoff_src_moved() {
    local repository="$1" commit="$2" dirty="$3"
    if [ -z "$commit" ]; then
        echo "oneoff.conf names no COMMIT"
        return 0
    fi
    if [ "$dirty" = "?" ]; then
        echo "git status could not read src/"
        return 0
    fi
    if [ "$dirty" != "0" ]; then
        echo "src/ has $dirty uncommitted change(s)"
        return 0
    fi
    if ! git -C "$repository" diff --quiet "$commit" HEAD -- src/ 2>/dev/null; then
        echo "src/ at HEAD $(git -C "$repository" rev-parse --short HEAD 2>/dev/null) differs from $commit's, or git cannot compare them"
        return 0
    fi
    return 1
}

# oneoff_gpu_name -> the name of the first GPU this job can see, as nvidia-smi
# prints it ("NVIDIA A100-PCIE-40GB"). Returns 1, saying why on stderr, when
# nvidia-smi is missing, fails, or names none: on a node with a card, a job
# that was given none sees none.
oneoff_gpu_name() {
    local listed status
    listed=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1)
    status=$?
    listed="${listed%%$'\n'*}"
    if [ "$status" -ne 0 ] || [ -z "${listed//[[:space:]]/}" ]; then
        echo "oneoff_gpu_name: nvidia-smi names no GPU for this job (exit $status): ${listed:-it printed nothing}" >&2
        return 1
    fi
    echo "$listed"
}

# oneoff_gpu_sampler_start <file> <stderr file> -> starts nvidia-smi writing one
# line per visible card to <file> every 5 seconds, "<timestamp>, <utilisation
# %>, <memory used MiB>", with what it says on stderr in <stderr file>, and sets
# ONEOFF_GPU_SAMPLER_PID. It runs in the job's own shell, beside the example's
# step. Whether that shell still sees the card while the step holds it is not
# measured, so a sampler that cannot start, ends early or writes nothing is no
# fault of the example: nothing here fails, and the summary then counts no
# sample. Call it in the current shell, never inside $( ), which would lose the
# PID.
oneoff_gpu_sampler_start() {
    ONEOFF_GPU_SAMPLER_PID=""
    ONEOFF_GPU_SAMPLER_STATUS=""
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 > "$1" 2> "$2" &
    ONEOFF_GPU_SAMPLER_PID=$!
}

# oneoff_gpu_sampler_stop -> stops the sampler oneoff_gpu_sampler_start
# started, and waits for it, so that its file is whole when this returns, and
# sets ONEOFF_GPU_SAMPLER_STATUS to the status it ended with: 143 for a sampler
# this stopped, anything else for one that had ended by itself. With no sampler
# running it does nothing, so it is safe to call twice and from an EXIT trap.
# It always returns 0.
oneoff_gpu_sampler_stop() {
    if [ -n "${ONEOFF_GPU_SAMPLER_PID:-}" ]; then
        kill "$ONEOFF_GPU_SAMPLER_PID" 2>/dev/null
        wait "$ONEOFF_GPU_SAMPLER_PID" 2>/dev/null
        ONEOFF_GPU_SAMPLER_STATUS=$?
        ONEOFF_GPU_SAMPLER_PID=""
    fi
    return 0
}

# oneoff_gpu_summary <file> -> "<samples> <highest utilisation %> <peak memory
# MiB>" of a sampler's file. A sample is a line whose second and third
# comma-separated fields are whole numbers; any other line (nvidia-smi's "[N/A]",
# a line cut short by the stop) is not counted. "0" alone, with no utilisation
# and no memory, when the file is missing, empty or holds no sample.
oneoff_gpu_summary() {
    if [ ! -s "$1" ]; then
        echo "0"
        return 0
    fi
    LC_ALL=C awk -F', *' '
        $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ {
            samples++
            if ($2 + 0 > util) util = $2 + 0
            if ($3 + 0 > peak) peak = $3 + 0
        }
        END {
            if (samples) printf "%d %d %d\n", samples, util, peak
            else print "0"
        }
    ' "$1"
}

# oneoff_gpu_backend <log> -> the array backend the example ended under: the
# name on the log's last BACKEND_AT_EXIT (scripts/run_example.py prints it), or
# "-" when there is none. Matched at the end of a line and not only on a whole
# one, for the reason oneoff_compute_s gives.
oneoff_gpu_backend() {
    local found
    found=$(LC_ALL=C grep -aoE 'BACKEND_AT_EXIT [A-Za-z0-9_-]+$' "$1" 2>/dev/null | tail -n 1)
    found="${found#BACKEND_AT_EXIT }"
    echo "${found:--}"
}

# oneoff_gpu_line <log> -> what create() said of the GPU: "gpu" when the log
# holds "GPU initialized:", else "gpu-fellback" when it holds "GPU not
# available", else "none". A spin system whose output is hushed prints neither,
# which is why oneoff_gpu_backend is read as well.
oneoff_gpu_line() {
    if LC_ALL=C grep -aqF 'GPU initialized:' "$1" 2>/dev/null; then
        echo gpu
    elif LC_ALL=C grep -aqF 'GPU not available' "$1" 2>/dev/null; then
        echo gpu-fellback
    else
        echo none
    fi
}

# oneoff_gpu_device <log> <forced> -> field 13 of a Python row of a GPU sweep,
# the device, which scripts/example_runtimes.py reads into its gpu_used column:
# "gpu" or "gpu-fellback" as oneoff_gpu_line reads them; with neither line,
# "gpu-noline" when the GPU was forced on this side (<forced> is 1) and "cpu"
# when it was not. These are the four values the whole-node runner that ran
# this corpus before wrote, so that the column reads alike in either's rows.
oneoff_gpu_device() {
    local line
    line=$(oneoff_gpu_line "$1")
    if [ "$line" != "none" ]; then
        echo "$line"
    elif [ "$2" = "1" ]; then
        echo gpu-noline
    else
        echo cpu
    fi
}

# oneoff_cpu_model -> the node's CPU model, the "Model name" of lscpu with the
# blanks around it trimmed, or "-" when lscpu is missing, fails or names none.
# Read in the shell alone, so that nothing but lscpu can be missing.
oneoff_cpu_model() {
    local line model=""
    while IFS= read -r line; do
        case "$line" in
            "Model name:"*)
                model="${line#Model name:}"
                break
                ;;
        esac
    done < <(LC_ALL=C lscpu 2>/dev/null)
    model="${model#"${model%%[![:space:]]*}"}"
    model="${model%"${model##*[![:space:]]}"}"
    echo "${model:--}"
}

# oneoff_kernel -> the node's kernel release, `uname -r`, or "-" when uname is
# missing or prints nothing.
oneoff_kernel() {
    local release
    release=$(uname -r 2>/dev/null)
    echo "${release:--}"
}
