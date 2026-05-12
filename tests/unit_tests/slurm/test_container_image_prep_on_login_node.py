"""Regression test for the single-writer container-image prep design.

On Slurm with podman-hpc, ``podman-hpc pull`` populates per-node local
podman storage, and ``podman-hpc migrate`` then writes a squashfs file
into shared scratch that all compute nodes mount read-only at run time.
mksquashfs refuses to overwrite files it can't parse as valid squashfs,
so two concurrent migrates of the same image into the same shared
scratch path corrupt the file mid-write and poison every subsequent
launch. Workers don't actually need their own pull: once the squashfs
exists in shared scratch, `podman-hpc run` on any node reads from it.

The fix: pull+migrate run once, on the login node, before sbatch is
ever submitted. The sbatch script no longer fans out pull/migrate.

This file verifies the helper that does the login-node prep.
"""
from unittest import mock

import pytest

from sky import exceptions
from sky.provision.slurm import instance as slurm_instance

_IMAGE = 'ghcr.io/timaeus-research/timaeus/gpu-runner:latest'
_LOGIN = {
    'server': 'ghcr.io',
    'username': 'x-access-token',
    'password': 'tok-with-shell-meta!@#$',
}


def _make_runner(return_code: int = 0):
    """Build a mock SSHCommandRunner whose run() returns the given rc."""
    runner = mock.MagicMock()
    runner.run.return_value = return_code
    return runner


def _called_commands(runner) -> list:
    """Extract the cmd string (first positional arg) from each run() call."""
    return [call.args[0] for call in runner.run.call_args_list]


def test_runs_login_then_pull_then_migrate_in_order():
    """All three steps fire, in order, when registry credentials are
    supplied."""
    runner = _make_runner()
    slurm_instance._prepare_container_image_on_login_node(
        runner, _IMAGE, docker_login_config=_LOGIN)

    cmds = _called_commands(runner)
    assert len(cmds) == 3, f'Expected exactly 3 commands, got {cmds!r}'

    # Order: login first (must come before pull so the pull is authed),
    # pull second (must come before migrate so there's a local image to
    # migrate), migrate third.
    assert 'podman-hpc login' in cmds[0], f'cmd 0 should be login: {cmds[0]!r}'
    assert 'podman-hpc pull' in cmds[1], f'cmd 1 should be pull: {cmds[1]!r}'
    assert 'podman-hpc migrate' in cmds[2], (
        f'cmd 2 should be migrate: {cmds[2]!r}')


def test_skips_login_when_no_credentials():
    """No docker_login_config => no `podman-hpc login` invocation. Pull
    and migrate still run (for public images)."""
    runner = _make_runner()
    slurm_instance._prepare_container_image_on_login_node(
        runner, _IMAGE, docker_login_config=None)

    cmds = _called_commands(runner)
    assert len(
        cmds) == 2, f'Expected exactly 2 commands (no login), got {cmds!r}'
    assert all('podman-hpc login' not in c for c in cmds), (
        f'login should not run without credentials: {cmds!r}')
    assert 'podman-hpc pull' in cmds[0]
    assert 'podman-hpc migrate' in cmds[1]


def test_does_not_fan_out_across_compute_nodes():
    """Pull and migrate must run on a single host (the login node), not
    fan out via srun across compute nodes. Concurrent migrates corrupt
    the shared squashfs.
    """
    runner = _make_runner()
    slurm_instance._prepare_container_image_on_login_node(
        runner, _IMAGE, docker_login_config=_LOGIN)

    for cmd in _called_commands(runner):
        # The whole point is to run these via SSH to one host, so the
        # command strings must not contain any srun fanout wrapper.
        assert 'srun' not in cmd, (
            f'Login-node prep must not invoke srun: {cmd!r}. The whole '
            f'point of this design is to keep pull+migrate single-writer.')


def test_image_and_credentials_are_shell_quoted():
    """Credentials and image references go through shlex.quote so shell
    metacharacters cannot break the command or inject shell behavior.
    """
    runner = _make_runner()
    slurm_instance._prepare_container_image_on_login_node(
        runner, _IMAGE, docker_login_config=_LOGIN)

    cmds = _called_commands(runner)
    # The password contains '!@#$' — must end up single-quoted.
    assert "'tok-with-shell-meta!@#$'" in cmds[0], (
        f'Password should be shlex-quoted in the login command: {cmds[0]!r}')


def test_raises_when_login_fails():
    """A non-zero return code on any step must surface as a CommandError,
    not silently fall through to the next step.
    """
    runner = _make_runner(return_code=1)
    with pytest.raises(exceptions.CommandError):
        slurm_instance._prepare_container_image_on_login_node(
            runner, _IMAGE, docker_login_config=_LOGIN)


def test_raises_when_migrate_fails_after_successful_pull():
    """Even when login + pull succeed, a failed migrate must raise so
    the launch fails fast instead of leaving a half-migrated squashfs
    blocking future launches.
    """
    runner = mock.MagicMock()
    # login=0, pull=0, migrate=1.
    runner.run.side_effect = [0, 0, 1]
    with pytest.raises(exceptions.CommandError):
        slurm_instance._prepare_container_image_on_login_node(
            runner, _IMAGE, docker_login_config=_LOGIN)
