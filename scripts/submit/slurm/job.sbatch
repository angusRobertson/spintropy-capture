#!/bin/bash -l
#SBATCH --job-name=spintropy-job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=tmp/slurm/%x-%j.out
#SPINTROPY-PARTITION: cpu
#
# Run ONE command in an allocation of its own, rather than in an interactive
# session that something else is using:
#
#   bash scripts/submit/slurm/submit.sh -c 8 -t 2:00:00 scripts/submit/slurm/job.sbatch -- \
#       .venv/bin/python scripts/run_example.py src/spintropy/examples/<path>.py
#   bash scripts/submit/slurm/submit.sh -c 4 scripts/submit/slurm/job.sbatch -- \
#       /sw/pkg/matlab/R2025b/bin/matlab -nodisplay -nosplash -batch "..."
#
# sbatch's options before the script name size it (-c CPUs, --mem, -t time;
# the defaults above are 4 CPUs, 1 hour, and the partition's memory per CPU).
# The command follows `--`. It runs from the repository root with this job's
# CPUs and nothing else, and the thread counts of BLAS and OpenMP are set to
# the CPUs allocated, because OpenBLAS otherwise sizes itself to the whole
# node.
#
# The output is tmp/slurm/<job name>-<job id>.out.

# Names this job as one of the project's own, which the runners require on a
# host whose compute goes through SLURM (guards_require_scheduler): any other
# job -- an interactive session's, whose CPUs are its user's -- is refused.
export SPINTROPY_JOB_SCRIPT=job.sbatch

set -o pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
[ "${1:-}" = "--" ] && shift
if [ $# -eq 0 ]; then
    echo "job.sbatch: no command given; put it after --" >&2
    exit 2
fi

threads="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export NUMEXPR_NUM_THREADS="$threads" VECLIB_MAXIMUM_THREADS="$threads"

echo "job        : $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname -s), CPUs $(awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status), $threads thread(s)"
echo "command    : $*"
echo "started    : $(date -Is)"
echo ""
"$@"
rc=$?
echo ""
echo "finished   : $(date -Is), exit $rc"
exit "$rc"
