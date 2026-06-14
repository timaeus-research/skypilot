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
    """A server at the min version should pass the gate (and proceed to read
    the local config, which we let fail to confirm the gate was cleared)."""
    with mock.patch(
            'sky.server.common.check_server_healthy_or_start_fn'), \
         mock.patch('sky.server.versions.get_remote_api_version',
                    return_value=server_constants
                    .MIN_SETUP_SLURM_SSH_API_VERSION), \
         mock.patch('sky.client.sdk.slurm_utils.get_slurm_ssh_config',
                    side_effect=FileNotFoundError) as mock_get_config:
        # Past the version gate, it reads the local config; we make that raise
        # to prove we got past the gate without needing a real config.
        with pytest.raises(FileNotFoundError):
            sdk.setup_slurm_ssh()
        mock_get_config.assert_called_once()
