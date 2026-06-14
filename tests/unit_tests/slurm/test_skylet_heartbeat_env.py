"""Regression tests: podman-hpc batch-step Skylet heartbeat/usage env.

On Slurm + podman-hpc with proctrack/cgroup, the Skylet is launched from
the sbatch batch step (so it survives cgroup cleanup), not from the normal
``start_skylet_on_head_node`` path. The batch-step launcher only exported
HOME and SKY_RUNTIME_DIR, so it dropped the heartbeat/usage context the
non-podman-hpc path prepends (SKYPILOT_HEARTBEAT_CLOUD/REGION/ZONE/
INSTANCE_TYPE/GPU_TYPE/GPUS_PER_NODE/NUM_NODES/USER/USE_SPOT and the usage
run id). Every podman-hpc Slurm cluster then emitted heartbeats with
cloud/region/zone/gpu/instance_type/user/use_spot = None and lost
usage-run-id tagging.

The fix writes those exports to an env file alongside the start signal and
has the batch step source it before launching the Skylet. These tests
assert the env reaches both ends:
  * ``start_skylet_on_head_node`` writes the env file (heartbeat exports +
    usage run id) before touching the start signal.
  * ``_sbatch_keep_alive_block`` sources that env file before
    ``attempt_skylet``.
"""
from unittest import mock

from sky.provision import common
from sky.provision import instance_setup
from sky.provision.slurm import instance as slurm_instance
from sky.skylet import constants as skylet_constants
from sky.usage import constants as usage_constants
from sky.utils import resources_utils


class _FakeResources:
    """Minimal stand-in for resources_lib.Resources.

    Exposes only the attributes _set_skypilot_env_var_cmd reads, so the
    test does not need to drive full cloud validation.
    """

    def __init__(self):
        self.use_spot = False
        self.cloud = 'Slurm'
        self.region = 'my-cluster'
        self.zone = 'gpu-partition'
        self.instance_type = 'h200-node'
        self.accelerators = {'H200': 8}

    def assert_launchable(self):  # pragma: no cover - not hit for slurm
        return self


def _cluster_info():
    head = common.InstanceInfo(instance_id='head',
                               internal_ip='10.0.0.1',
                               external_ip=None,
                               tags={})
    return common.ClusterInfo(
        instances={'head': [head]},
        head_instance_id='head',
        provider_name='slurm',
        provider_config={'container_runtime': 'podman-hpc'},
    )


def test_start_skylet_writes_heartbeat_and_usage_env(monkeypatch):
    """The podman-hpc branch must write the heartbeat/usage exports to the
    env file (and only then touch the start signal)."""
    captured = {}

    class _FakeRunner:

        def run(self, cmd, **kwargs):
            captured['cmd'] = cmd
            return 0, '', ''

    monkeypatch.setattr(instance_setup.provision, 'get_command_runners',
                        lambda *a, **k: [_FakeRunner()])

    instance_setup.start_skylet_on_head_node(
        cluster_name=resources_utils.ClusterName(display_name='my-cluster',
                                                 name_on_cloud='my-cluster'),
        cluster_info=_cluster_info(),
        ssh_credentials={},
        launched_resources=_FakeResources(),
    )

    cmd = captured['cmd']
    # Heartbeat context that previously went missing on podman-hpc.
    assert 'SKYPILOT_HEARTBEAT_CLOUD' in cmd
    assert 'SKYPILOT_HEARTBEAT_REGION' in cmd
    assert 'SKYPILOT_HEARTBEAT_ZONE' in cmd
    assert 'SKYPILOT_HEARTBEAT_INSTANCE_TYPE' in cmd
    assert 'SKYPILOT_HEARTBEAT_GPU_TYPE' in cmd
    assert 'SKYPILOT_HEARTBEAT_GPUS_PER_NODE' in cmd
    assert 'SKYPILOT_HEARTBEAT_NUM_NODES' in cmd
    assert 'SKYPILOT_HEARTBEAT_USER' in cmd
    assert 'SKYPILOT_HEARTBEAT_USE_SPOT' in cmd
    # Usage run id is exported (usage_lib prefers the env var over the
    # on-disk file).
    assert usage_constants.USAGE_RUN_ID_ENV_VAR in cmd
    # Written to the env file the batch step sources, then the signal is
    # touched (env file before signal so the batch step never sources a
    # half-written file).
    assert skylet_constants.SLURM_SKYLET_ENV_FILE in cmd
    assert skylet_constants.SLURM_SKYLET_START_SIGNAL in cmd
    env_idx = cmd.index(f'mv $HOME/{skylet_constants.SLURM_SKYLET_ENV_FILE}')
    signal_idx = cmd.index(f'touch $HOME/'
                           f'{skylet_constants.SLURM_SKYLET_START_SIGNAL}')
    assert env_idx < signal_idx


def test_start_skylet_signal_only_when_not_podman_hpc(monkeypatch):
    """Non-podman-hpc Slurm must not take the signal-file branch (it goes
    through the normal MAYBE_SKYLET_RESTART_CMD path)."""
    captured = {}

    class _FakeRunner:

        def run(self, cmd, **kwargs):
            captured['cmd'] = cmd
            return 0, '', ''

    monkeypatch.setattr(instance_setup.provision, 'get_command_runners',
                        lambda *a, **k: [_FakeRunner()])

    info = _cluster_info()
    info.provider_config = {'container_runtime': 'pyxis'}

    instance_setup.start_skylet_on_head_node(
        cluster_name=resources_utils.ClusterName(display_name='my-cluster',
                                                 name_on_cloud='my-cluster'),
        cluster_info=info,
        ssh_credentials={},
        launched_resources=_FakeResources(),
    )
    assert skylet_constants.SLURM_SKYLET_ENV_FILE not in captured['cmd']
    assert skylet_constants.SLURM_SKYLET_START_SIGNAL not in captured['cmd']


def test_sbatch_keep_alive_sources_env_before_skylet():
    """The batch-step launcher must source the env file (with allexport)
    before exec'ing the Skylet, so the heartbeat exports propagate."""
    block = slurm_instance._sbatch_keep_alive_block(  # pylint: disable=protected-access
        container_image='ghcr.io/x/img:latest',
        proctrack_type='cgroup',
        container_runtime='podman-hpc',
        sky_cluster_home_dir='/home/u/.sky_cluster',
        skypilot_runtime_dir='/tmp/skypilot_runtime',
        cluster_name_on_cloud='my-cluster',
        num_nodes=2,
    )
    env_file = (f'/tmp/skypilot_runtime/'
                f'{skylet_constants.SLURM_SKYLET_ENV_FILE}')
    # Sourced with allexport so the exports reach the Skylet process.
    assert f'set -a; [ -f {env_file} ] && . {env_file}; set +a' in block
    # And sourced before the Skylet is launched.
    source_idx = block.index(f'. {env_file}')
    skylet_idx = block.index('python -m sky.skylet.attempt_skylet')
    assert source_idx < skylet_idx
