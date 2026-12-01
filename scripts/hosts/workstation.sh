# shellcheck shell=bash
# WORKSTATION -- one Linux box with no scheduler: a desktop, or a server that
# one person or one group runs work on directly. The other configuration is
# HPC, a SLURM cluster, whose worked example is scripts/hosts/cosmos.sh.
# Chosen in scripts/host.conf (HOST_PROFILE=workstation); it is never detected.
#
# Sourced by scripts/lib/host_profile.sh. Every value is ${VAR:-...}, so the
# environment and scripts/host.conf still override it.
#
# What runs here: either side of one example by hand, the physics-test parity
# runner (scripts/run_test_parity.sh), the instrumenter, the capture manifest,
# the comparison and the table builders. The sweep (scripts/oneoff_sweep.py)
# does not: it submits SLURM job arrays, and its job script reads SLURM's
# environment.
#
# What is not set here, and why:
#
#   - MATLAB. Name the binary in scripts/host.conf when it is not
#     /usr/local/bin/matlab or the first matlab on PATH, which is where the
#     harness looks when nothing names one (guards_matlab_bin in
#     scripts/lib/runner_guards.sh).
#   - A display. MATLAB draws some examples' figures, and R2025b aborts at the
#     first figure it draws without one. A desktop session has a DISPLAY. On a
#     box without one, run the MATLAB command under a virtual X server, such
#     as `xvfb-run -a <command>`.
#   - The CPUs. The physics-test runner pins itself to CPUs read from the
#     process's own CPU mask, and `taskset -c <cpus>` holds a run by hand to a
#     share of the box's CPUs. Nothing on this path bounds memory.

# ---------------------------------------------------------------- identity ---
# What the runners print, and what a runner labels by host.
HOST_LABEL="${HOST_LABEL:-workstation}"

# ------------------------------------------------------------- scheduler ---
# No scheduler: the runners compute in the shell that starts them
# (guards_require_scheduler in scripts/lib/runner_guards.sh).
HOST_SCHEDULER="${HOST_SCHEDULER:-none}"

# --------------------------------------------------------- where it writes ---
# A run's throwaway files go to the repository's tmp/, never to /tmp, which is
# the box's root disk. The physics-test runner also points MATLAB's TMPDIR here.
GUARDS_SCRATCH_ROOT="${GUARDS_SCRATCH_ROOT:-$HOST_PROFILE_REPO/tmp}"
