"""The harness's two configurations, HPC and workstation, as the host layer loads them.

WHAT THIS PINS.

1. THE WORKSTATION PROFILE LOADS. With HOST_PROFILE=workstation,
   scripts/lib/host_profile.sh sources scripts/hosts/workstation.sh, which
   gives HOST_SCHEDULER=none, the label ``workstation`` and a scratch root in
   the repository's tmp/, not the box's /tmp.
2. THE REFUSAL OUTSIDE A JOB FOLLOWS THE PROFILE. guards_require_scheduler in
   scripts/lib/runner_guards.sh lets a run start in a shell outside any job
   under the workstation profile, and refuses it under the HPC profile,
   scripts/hosts/cosmos.sh, whose compute goes through SLURM.

Every run is a fresh bash with an environment of its own: no SLURM_*
variable, and GUARDS_HOST_CONF naming a file that does not exist, so neither
the shell that runs pytest nor this device's scripts/host.conf can decide an
answer. HOST_PROFILE is given, so no detector asks the scheduler anything.

HOST_CONFIGURATIONS_TREE names the tree whose scripts are tested: this
repository by default, or a private copy of its scripts/lib/ and
scripts/hosts/, against which a mutant must make these tests fail.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from _paths import ROOT

#: The tree under test: the repository this file sits in, unless HOST_CONFIGURATIONS_TREE names another.
TREE = Path(os.environ.get('HOST_CONFIGURATIONS_TREE', str(ROOT))).resolve()


def run_bash(script: str, profile: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run a bash script with the tree as $1, under one profile, in an environment with no SLURM variable."""
    # Only what bash and the host layer need; the device's own host.conf is replaced by a missing file
    environment = {
        'PATH': f'/usr/bin{os.pathsep}/bin',
        'HOME': os.environ.get('HOME', str(tmp_path)),
        'LANG': 'C',
        'HOST_PROFILE': profile,
        'GUARDS_HOST_CONF': str(tmp_path / 'no-host.conf'),
    }
    assert not any(name.startswith('SLURM_') for name in environment)
    return subprocess.run(
        ['bash', '-c', script, 'host-configurations', str(TREE)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


def loaded_values(profile: str, tmp_path: Path) -> dict[str, str]:
    """The host layer's values after sourcing host_profile.sh under one profile."""
    script = (
        '. "$1/scripts/lib/host_profile.sh" || exit 9\n'
        'for name in HOST_PROFILE HOST_PROFILE_FILE HOST_SCHEDULER HOST_LABEL GUARDS_SCRATCH_ROOT; do\n'
        '    printf "%s=%s\\n" "$name" "${!name:-}"\n'
        'done\n'
    )
    result = run_bash(script, profile, tmp_path)
    assert result.returncode == 0, result.stderr
    return dict(line.split('=', 1) for line in result.stdout.splitlines())


def scheduler_check(profile: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Source runner_guards.sh under one profile and run guards_require_scheduler; its status is the exit status."""
    script = '. "$1/scripts/lib/runner_guards.sh" || exit 9\nguards_require_scheduler\n'
    return run_bash(script, profile, tmp_path)


class TestTheWorkstationProfile:
    """HOST_PROFILE=workstation loads scripts/hosts/workstation.sh and what it sets."""

    def test_the_profile_file_is_the_workstation_profile(self, tmp_path: Path) -> None:
        values = loaded_values('workstation', tmp_path)
        assert values['HOST_PROFILE'] == 'workstation'
        assert values['HOST_PROFILE_FILE'] == str(TREE / 'scripts' / 'hosts' / 'workstation.sh')

    def test_it_names_no_scheduler_and_its_label(self, tmp_path: Path) -> None:
        values = loaded_values('workstation', tmp_path)
        assert values['HOST_SCHEDULER'] == 'none'
        assert values['HOST_LABEL'] == 'workstation'

    def test_its_scratch_is_the_repository_tmp(self, tmp_path: Path) -> None:
        values = loaded_values('workstation', tmp_path)
        assert values['GUARDS_SCRATCH_ROOT'] == str(TREE / 'tmp')


class TestTheRefusalOutsideAJob:
    """guards_require_scheduler lets a workstation run start, and refuses an HPC run outside a job."""

    def test_the_workstation_profile_starts_outside_a_job(self, tmp_path: Path) -> None:
        result = scheduler_check('workstation', tmp_path)
        assert result.returncode == 0, result.stderr
        assert 'REFUSING' not in result.stderr

    def test_the_hpc_profile_refuses_outside_a_job(self, tmp_path: Path) -> None:
        result = scheduler_check('cosmos', tmp_path)
        assert result.returncode == 1, result.stderr
        assert 'REFUSING TO START' in result.stderr
        assert 'this shell is not inside a job' in result.stderr


@pytest.mark.parametrize('profile', ['workstation', 'cosmos'])
def test_both_profiles_are_in_the_tree(profile: str) -> None:
    """A premise: the two profiles the tests above load are files of the tree under test."""
    assert (TREE / 'scripts' / 'hosts' / f'{profile}.sh').is_file()
