"""Regression test: login shells must source ~/.bashrc on podman-hpc.

When a podman-hpc cluster is launched and the user `ssh`es in, the session
runs through Dropbear, which starts a *login* shell. Login shells source
``~/.profile`` but never ``~/.bashrc``. On podman-hpc, SkyPilot bind-mounts a
fresh runtime dir as ``/root``, which shadows the image's default
``/root/.profile`` (the file that, on Debian/Ubuntu, normally bridges to
``~/.bashrc``). SkyPilot then recreates ``~/.profile`` with only its own
exports, so the bridge is lost: ``~/.bashrc`` is written (conda init, the sudo
alias, user customizations) but never sourced over SSH.

These tests use a real ``bash`` login shell to verify that the snippet SkyPilot
appends to ``~/.profile`` restores the bridge.
"""

import os
import subprocess

from sky.provision.slurm.instance import _SOURCE_BASHRC_FROM_PROFILE


def _run_login_shell(home: str, cmd: str) -> str:
    """Run `cmd` in a bash *login* shell with HOME set, like Dropbear does."""
    env = {**os.environ, 'HOME': home}
    # `-l` makes bash a login shell (sources ~/.profile, not ~/.bashrc),
    # matching the interactive SSH session Dropbear spawns.
    result = subprocess.run(['bash', '-l', '-c', cmd],
                            env=env,
                            cwd=home,
                            capture_output=True,
                            text=True,
                            check=False)
    return result.stdout.strip()


def test_login_shell_sources_bashrc(tmp_path):
    """SkyPilot's ~/.profile bridge makes a login shell source ~/.bashrc."""
    home = str(tmp_path)
    # Stand-in for what conda init / the sudo alias / user customizations
    # write to ~/.bashrc.
    (tmp_path / '.bashrc').write_text('export SKY_BASHRC_MARKER=sourced\n')
    # Mimic the ~/.profile SkyPilot produces: its own exports, then the
    # bridge appended last.
    (tmp_path / '.profile').write_text('export PATH="/usr/local/bin:$PATH"\n'
                                       f'{_SOURCE_BASHRC_FROM_PROFILE}\n')

    assert _run_login_shell(home, 'echo "$SKY_BASHRC_MARKER"') == 'sourced'


def test_login_shell_without_bridge_does_not_source_bashrc(tmp_path):
    """Control: without the bridge, a login shell ignores ~/.bashrc.

    This documents the bug and proves the test above is meaningful (i.e. it
    is the bridge, not some ambient system config, that sources ~/.bashrc).
    """
    home = str(tmp_path)
    (tmp_path / '.bashrc').write_text('export SKY_BASHRC_MARKER=sourced\n')
    (tmp_path / '.profile').write_text('export PATH="/usr/local/bin:$PATH"\n')

    assert _run_login_shell(home, 'echo "$SKY_BASHRC_MARKER"') == ''


def test_bridge_is_guarded_for_non_bash_shells(tmp_path):
    """The bridge only runs under bash and only when ~/.bashrc exists.

    A POSIX `sh` login shell (no BASH_VERSION) must not choke on the snippet
    even when ~/.bashrc is absent.
    """
    home = str(tmp_path)
    (tmp_path / '.profile').write_text(f'{_SOURCE_BASHRC_FROM_PROFILE}\n')
    # No ~/.bashrc on purpose; the snippet must be a no-op, not an error.
    result = subprocess.run(['sh', '-c', f'. {home}/.profile && echo ok'],
                            capture_output=True,
                            text=True,
                            check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'ok'
