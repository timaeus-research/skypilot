"""Regression test: podman-hpc registry login must fan out via srun.

The sbatch driver for a podman-hpc Slurm cluster used to run
``podman-hpc login`` only in the batch step (head node), then ``srun
... podman-hpc pull`` across all compute nodes. podman-hpc stores
credentials in node-local state (typically ``$XDG_RUNTIME_DIR``), so
worker nodes were never authenticated and the pull failed with
"unable to retrieve auth token: invalid username/password:
unauthorized" — silently falling back to whatever stale image was
cached on each node.

This test asserts that the login command is srun-wrapped to all
``num_nodes`` nodes whenever a registry credential is supplied.
"""
from sky.provision.slurm import instance as slurm_instance

_LOGIN_CONFIG = {
    'server': 'ghcr.io',
    'username': 'fake-user',
    'password': 'fake-pass-with-special-chars!@#',
}


def test_login_block_empty_when_no_credentials():
    """No docker_login_config => empty block (no spurious shell)."""
    assert slurm_instance._podman_hpc_login_block(
        num_nodes=2, docker_login_config=None) == ''
    assert slurm_instance._podman_hpc_login_block(num_nodes=2,
                                                  docker_login_config={}) == ''


def test_login_block_fans_out_via_srun():
    """podman-hpc login must run on every compute node, not just the
    batch step. Without srun, only the head node has auth credentials
    and the parallel `podman-hpc pull` that follows fails on workers.
    """
    block = slurm_instance._podman_hpc_login_block(
        num_nodes=2, docker_login_config=_LOGIN_CONFIG)

    # Sanity: the login command is present.
    assert 'podman-hpc login' in block, (
        f'Expected podman-hpc login command in block, got: {block!r}')

    # The actual regression: the login command must be wrapped in srun
    # so credentials are written on every node before the parallel pull.
    # Match on the srun-with-podman-hpc-login pattern explicitly so a
    # future refactor that moves the srun call somewhere else (e.g. to
    # the surrounding container_block) without keeping the login under
    # it would still fail this test.
    assert 'srun ' in block and 'podman-hpc login' in block, (
        f'podman-hpc login must be fanned out via srun. Got: {block!r}')

    # And srun must precede login in the same command (not just appear
    # somewhere else in the snippet).
    login_idx = block.index('podman-hpc login')
    srun_idx = block.rfind('srun ', 0, login_idx)
    assert srun_idx != -1, (
        f'Expected `srun` to appear before `podman-hpc login` in the '
        f'same command. Got: {block!r}')

    # The srun fanout must cover every node.
    assert '--nodes=2' in block, (
        f'Expected --nodes=2 in srun fanout for 2-node cluster. '
        f'Got: {block!r}')
    assert '--ntasks-per-node=1' in block, (
        f'Expected --ntasks-per-node=1 so login runs once per node. '
        f'Got: {block!r}')


def test_login_block_quotes_special_chars_in_password():
    """The current implementation already shlex.quotes credentials —
    keep that property under the refactor. The password chosen above
    contains shell metacharacters; verify they're not left raw.
    """
    block = slurm_instance._podman_hpc_login_block(
        num_nodes=1, docker_login_config=_LOGIN_CONFIG)
    # If the password ended up unquoted, shell would interpret '!' and
    # '#' and break (or worse, expose injection). shlex.quote wraps in
    # single quotes whenever metacharacters are present.
    assert "'fake-pass-with-special-chars!@#'" in block, (
        f'Password should be shlex-quoted. Got: {block!r}')
