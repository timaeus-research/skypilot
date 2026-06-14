"""Unit tests for the setup_slurm_ssh SDK version gate.

setup_slurm_ssh is decorated with @versions.minimal_api_version so that a
new client calling an old server gets a readable APINotSupportedError instead
of a raw 404 from the (non-existent) endpoint.
"""
from unittest import mock

import pytest

from sky import exceptions
from sky.client import sdk
from sky.server import constants as server_constants


def test_setup_slurm_ssh_rejects_old_server():
    """An old server (below the min version) should raise APINotSupportedError
    before any network/credential work happens."""
    old_version = server_constants.MIN_SETUP_SLURM_SSH_API_VERSION - 1
    with mock.patch(
            'sky.server.common.check_server_healthy_or_start_fn'), \
         mock.patch('sky.server.versions.get_remote_api_version',
                    return_value=old_version), \
         mock.patch('sky.client.sdk.slurm_utils.get_slurm_ssh_config') \
            as mock_get_config:
        with pytest.raises(exceptions.APINotSupportedError):
            sdk.setup_slurm_ssh()
        # The version gate should short-circuit before reading any local
        # Slurm SSH credentials.
        mock_get_config.assert_not_called()


def test_setup_slurm_ssh_allows_new_server():
    """A server at the min version should pass the gate and proceed.

    This test is written to *exercise the version gate itself*, not merely the
    function body. The @versions.minimal_api_version decorator is the only
    thing that calls get_remote_api_version() on this code path -- the
    setup_slurm_ssh body never inspects the remote version. So we assert that
    get_remote_api_version was actually invoked. If the decorator is dropped,
    that call never happens and this test fails, even though the body would
    still raise FileNotFoundError. (Verified: with the decorator removed,
    the previous version of this test still passed -- it was not
    discriminating.)
    """
    with mock.patch(
            'sky.server.common.check_server_healthy_or_start_fn'), \
         mock.patch('sky.server.versions.get_remote_api_version',
                    return_value=server_constants
                    .MIN_SETUP_SLURM_SSH_API_VERSION) as mock_get_version, \
         mock.patch('sky.client.sdk.slurm_utils.get_slurm_ssh_config',
                    side_effect=FileNotFoundError) as mock_get_config:
        # Past the version gate, it reads the local config; we make that raise
        # to prove we got past the gate without needing a real config.
        with pytest.raises(FileNotFoundError):
            sdk.setup_slurm_ssh()
        # Discriminating assertion: the version gate must have consulted the
        # remote API version. This only happens because the decorator wraps
        # the function; without it, get_remote_api_version is never called.
        mock_get_version.assert_called()
        # And the gate must have been *cleared* (not short-circuited), so the
        # body ran and read the local config exactly once.
        mock_get_config.assert_called_once()
