"""Slurm instance provisioning."""

import json
import os
import random
import shlex
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import colorama

from sky import exceptions
from sky import sky_logging
from sky import skypilot_config
from sky.adaptors import slurm
from sky.provision import common
from sky.provision import constants
from sky.provision import logging as provision_logging
from sky.provision.slurm import utils as slurm_utils
from sky.skylet import constants as skylet_constants
from sky.utils import command_runner
from sky.utils import common_utils
from sky.utils import env_options
from sky.utils import rich_utils
from sky.utils import status_lib
from sky.utils import subprocess_utils
from sky.utils import timeline
from sky.utils import ux_utils

logger = sky_logging.init_logger(__name__)

PROVISION_SCRIPTS_DIRECTORY_NAME = '.sky_provision'

# podman-hpc 1.1.0's migrate step replaces a moved tag by renaming the
# previous image's 'repo:tag' name to the bare 'repo' (drop_tag in
# migrate2scratch.py) instead of removing the name. The second time the
# same tag moves, two images end up holding the identical bare name, and
# podman (>= 4.9) then refuses to load the read-only squash store entirely:
#   Error: read-only image store assigns the same name to multiple images
# After that, every podman command on every node exits 125 until the store
# is repaired. Fixed upstream in podman-hpc v1.1.1 (commit d6f9fd9), which
# removes names instead of renaming them.
#
# This script applies the upstream fix's semantics pre-emptively, editing
# names in images.json without removing any image or squash file (files
# may be mounted by running clusters, and generations can share squash
# files, so deletion is never safe here):
#   1. Prevention: strip the bare-name variants of the target image
#      (argv[1]) from every holder, so the upcoming pull's drop_tag
#      rename always lands on a free name. Variants cover podman's
#      name normalization (docker.io/, docker.io/library/, localhost/).
#      Digest references never collide and are left alone.
#   2. Self-heal: for names already claimed by multiple images (a store
#      poisoned before this fix), keep the newest claimant and strip the
#      name from the rest.
# Records left nameless stay in the store as dangling images, matching
# what upstream's fixed drop_tag produces. The rewrite is atomic
# (os.replace); concurrent pulls' own non-atomic writes are a pre-existing
# podman-hpc limitation. Editing the JSON directly also works while podman
# itself cannot load the store. Must stay Python 3.6 compatible (login
# nodes run SLES python3.6).
_FREE_SQUASH_STORE_NAMES_PY = """\
import json
import os
import sys
import tempfile
import time

squash_dir = os.environ.get('SQUASH_DIR')
if not squash_dir:
    scratch = os.environ.get('SCRATCH')
    if not scratch:
        print('[container] SQUASH_DIR and SCRATCH unset; '
              'skipping squash store check')
        sys.exit(0)
    squash_dir = os.path.join(scratch, 'storage')
images_json = os.path.join(squash_dir, 'overlay-images', 'images.json')
print('[container] Checking squash store ' + images_json)
if not os.path.exists(images_json):
    sys.exit(0)

images = None
for attempt in range(3):
    try:
        with open(images_json) as f:
            images = json.load(f)
        break
    except ValueError:
        # Concurrent non-atomic writer (podman-hpc migrate); retry.
        time.sleep(1)
if images is None:
    sys.exit('[container] images.json unreadable after retries')

changed = False

# Prevention: free the bare names drop_tag could mint for the target.
# Tag detection deliberately mirrors podman-hpc's get_img_info.
target = sys.argv[1] if len(sys.argv) > 1 else ''
bare_names = set()
if target and '@' not in target:
    if ':' not in target:
        target = target + ':latest'
    bare = ':'.join(target.split(':')[:-1])
    for prefix in ('', 'docker.io/', 'docker.io/library/', 'localhost/'):
        bare_names.add(prefix + bare)
for img in images:
    names = img.get('names') or []
    kept = [n for n in names if n not in bare_names]
    if len(kept) != len(names):
        print('[container] Freeing bare name(s) held by ' + img['id'][:12])
        img['names'] = kept
        changed = True

# Self-heal: names still claimed by more than one image.
claimants_by_name = {}
for img in images:
    for name in img.get('names') or []:
        claimants_by_name.setdefault(name, {})[img['id']] = img
for name, by_id in claimants_by_name.items():
    if len(by_id) < 2:
        continue
    # Keep the newest build; older claimants are superseded generations.
    # (Lexicographic compare of 'created' is close enough: it can only
    # misorder same-second builds, which are equally stale.)
    claimants = sorted(by_id.values(), key=lambda i: i.get('created') or '')
    for img in claimants[:-1]:
        print('[container] Stripping duplicated name ' + name +
              ' from ' + img['id'][:12])
        img['names'] = [n for n in (img.get('names') or []) if n != name]
        changed = True

if changed:
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(images_json))
    with os.fdopen(fd, 'w') as f:
        json.dump(images, f)
    os.replace(tmp_path, images_json)
"""


def _prevent_squash_store_name_collisions(
        login_node_runner: 'command_runner.SSHCommandRunner',
        container_image: str) -> None:
    """Free squash-store image names that would (or already do) collide.

    See _FREE_SQUASH_STORE_NAMES_PY for why collisions appear. Called
    before ``podman-hpc pull`` so the migrate step inside the pull can
    never mint a duplicate name, and so a store poisoned before this fix
    self-heals on the next launch.
    """
    heal_cmd = (f'python3 -c {shlex.quote(_FREE_SQUASH_STORE_NAMES_PY)} '
                f'{shlex.quote(container_image)}')
    rc, stdout, stderr = login_node_runner.run(
        heal_cmd,
        log_path=str(provision_logging.get_log_path()),
        stream_logs=False,
        require_outputs=True)
    subprocess_utils.handle_returncode(
        rc,
        heal_cmd,
        'Failed to free stale image names in the podman-hpc squash store.',
        stderr=f'{stdout}\n{stderr}')


def _prepare_container_image_on_login_node(
    login_node_runner: 'command_runner.SSHCommandRunner',
    container_image: str,
    docker_login_config: Optional[Dict[str, str]],
) -> None:
    """Pull the container image to shared scratch from the Slurm login
    node, before sbatch is submitted.

    ``podman-hpc pull`` downloads the image and automatically migrates
    it to a squashfs file in shared scratch that every compute node
    mounts read-only at run time. Workers never need their own pull.
    Already-cached layers are skipped, so re-pulls of an unchanged
    image only cost a registry manifest check.

    This must run on a single host. mksquashfs refuses to overwrite
    files it cannot parse as valid squashfs, so two concurrent pulls
    targeting the same content-addressed path in shared scratch corrupt
    the file mid-write and poison every subsequent launch. Doing it
    once from the login node sidesteps the race entirely.
    """
    quoted_image = shlex.quote(container_image)

    if docker_login_config:
        server = docker_login_config['server']
        username = docker_login_config['username']
        password = docker_login_config['password']
        logger.info(f'[container] Logging in to {server}')
        login_cmd = (f'podman-hpc login '
                     f'--username {shlex.quote(username)} '
                     f'--password {shlex.quote(password)} '
                     f'{shlex.quote(server)}')
        rc = login_node_runner.run(login_cmd,
                                   log_path=str(
                                       provision_logging.get_log_path()),
                                   stream_logs=False)
        subprocess_utils.handle_returncode(
            rc, login_cmd, f'podman-hpc login to {server!r} failed.')

    logger.info('[container] Checking squash store for stale image names')
    _prevent_squash_store_name_collisions(login_node_runner, container_image)

    logger.info(f'[container] Pulling image with podman-hpc: {container_image}')
    pull_cmd = f'podman-hpc pull {quoted_image}'
    rc = login_node_runner.run(pull_cmd,
                               log_path=str(provision_logging.get_log_path()),
                               stream_logs=False)
    subprocess_utils.handle_returncode(
        rc, pull_cmd, f'podman-hpc pull {container_image!r} failed.')


# crun is required to preserve the user's supplementary groups inside
# podman-hpc containers via `--group-add keep-groups`. podman-hpc selects
# crun automatically when it is on PATH and otherwise falls back to runc,
# which silently drops supplementary groups -> group-owned shared dirs
# (e.g. a Lustre /projects tree, typically mode 2770 owned by a project
# group) become inaccessible inside the container. When no system crun is
# present we download this pinned static release. sha256 values are for the
# official assets at:
#   github.com/containers/crun/releases/download/<ver>/crun-<ver>-linux-<arch>
_CRUN_VERSION = '1.28'
_CRUN_SHA256_BY_ARCH = {
    'arm64': 'cc1e8ec89aef1422e0741be196f9ed099e2e09d2f48f30f27cd44a22ef1f0342',
    'amd64': '2aa6b7024a9c9f153895c0d11ae233d3758f54844011c3a039e3e89048d01d42',
}


def _ensure_crun(
    login_node_runner: 'command_runner.SSHCommandRunner',
    crun_dir: str,
) -> Optional[str]:
    """Ensure a crun OCI runtime is available for podman-hpc.

    Under the runc runtime, rootless containers drop the user's
    supplementary groups, so group-owned shared directories (e.g. a
    Lustre /projects tree, typically mode 2770 owned by a project group)
    are inaccessible inside the container. crun, combined with the
    ``--group-add keep-groups`` run flag, preserves the host supplementary
    GIDs so the kernel grants group access.

    Prefers a system-installed crun. If none is found, downloads a pinned
    static binary (verified by sha256) into ``crun_dir`` on the shared
    filesystem, so every compute node can exec it via an absolute path.
    The install is idempotent: an already-present, checksum-matching
    binary is reused across launches.

    Returns the absolute crun path, or None if crun could not be made
    available (the caller then proceeds with runc, and group-owned mounts
    stay inaccessible).
    """
    arm64_sha = _CRUN_SHA256_BY_ARCH['arm64']
    amd64_sha = _CRUN_SHA256_BY_ARCH['amd64']
    # Brace-free POSIX shell (no functions/case) so it embeds cleanly in
    # an f-string. Emits a single CRUN_PATH=<abs-path> line on success or
    # CRUN_ERR=<reason> on failure. Every failure branch rm's the temp
    # download so partial/untrusted binaries never linger on shared NFS.
    script = (
        f'set -u\n'
        f'CRUN_DIR={shlex.quote(crun_dir)}\n'
        f'VERSION={_CRUN_VERSION}\n'
        f'm=$(uname -m)\n'
        f'if [ "$m" = aarch64 ]; then arch=arm64; sha={arm64_sha}\n'
        f'elif [ "$m" = x86_64 ]; then arch=amd64; sha={amd64_sha}\n'
        f'else echo "CRUN_ERR=unsupported_arch:$m"; exit 0; fi\n'
        # Prefer a system crun (valid on every node at the same path).
        f'if command -v crun >/dev/null 2>&1; then '
        f'echo "CRUN_PATH=$(command -v crun)"; exit 0; fi\n'
        f'target="$CRUN_DIR/crun-$VERSION-$arch"\n'
        # Reuse a previously downloaded, checksum-matching binary.
        f'if [ -x "$target" ] && echo "$sha  $target" | '
        f'sha256sum -c - >/dev/null 2>&1; then '
        f'echo "CRUN_PATH=$target"; exit 0; fi\n'
        f'if ! mkdir -p "$CRUN_DIR"; then echo "CRUN_ERR=mkdir"; exit 1; fi\n'
        f'tmp=$(mktemp "$CRUN_DIR/.crun.XXXXXX")\n'
        f'if [ -z "$tmp" ]; then echo "CRUN_ERR=mktemp"; exit 1; fi\n'
        f'url="https://github.com/containers/crun/releases/download/'
        f'$VERSION/crun-$VERSION-linux-$arch"\n'
        f'if ! curl -fsSL --connect-timeout 30 --max-time 600 '
        f'-o "$tmp" "$url"; then '
        f'rm -f "$tmp"; echo "CRUN_ERR=download"; exit 1; fi\n'
        f'chmod +x "$tmp"\n'
        f'if ! echo "$sha  $tmp" | sha256sum -c - >/dev/null 2>&1; then '
        f'rm -f "$tmp"; echo "CRUN_ERR=sha256"; exit 1; fi\n'
        f'if ! "$tmp" --version >/dev/null 2>&1; then '
        f'rm -f "$tmp"; echo "CRUN_ERR=exec"; exit 1; fi\n'
        # Atomic publish so concurrent launches never see a partial binary.
        f'if ! mv -f "$tmp" "$target"; then '
        f'rm -f "$tmp"; echo "CRUN_ERR=install"; exit 1; fi\n'
        f'echo "CRUN_PATH=$target"\n')
    cmd = f'bash -c {shlex.quote(script)}'
    rc, stdout, stderr = login_node_runner.run(
        cmd,
        log_path=str(provision_logging.get_log_path()),
        stream_logs=False,
        require_outputs=True)
    crun_path: Optional[str] = None
    err: Optional[str] = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith('CRUN_PATH='):
            crun_path = line[len('CRUN_PATH='):].strip()
        elif line.startswith('CRUN_ERR='):
            err = line[len('CRUN_ERR='):].strip()
    if crun_path:
        # The caller uses this as a fallback only: at run time the compute
        # node prefers its own `command -v crun` and uses this path if none.
        logger.info(f'[container] crun OCI runtime for podman-hpc available '
                    f'(fallback path on shared NFS): {crun_path}')
        return crun_path
    logger.warning(
        f'{colorama.Fore.YELLOW}[container] Could not provision a crun OCI '
        f'runtime on shared NFS (reason: {err or f"rc={rc}, {stderr}"}). '
        f'podman-hpc will use a crun found on the compute node if present, '
        f'else fall back to runc, which drops supplementary groups: '
        f'group-owned shared directories (e.g. /projects) would then be '
        f'inaccessible inside the container. Install crun on the cluster, or '
        f'ensure the login node can reach github.com, to resolve this.'
        f'{colorama.Style.RESET_ALL}')
    return None


def _sbatch_log_path(base_dir: str, job_id: str) -> str:
    return f'{base_dir}/{PROVISION_SCRIPTS_DIRECTORY_NAME}/slurm-{job_id}.out'


_DEFAULT_POLL_INTERVAL_SECONDS = 2
# Default KillWait is 30 seconds, so we add some buffer time here.
_JOB_TERMINATION_TIMEOUT_SECONDS = 60
# Sentinel for safe attribute access on optional JobInfo.
_EMPTY_JOB_INFO = slurm.JobInfo(job_id='',
                                state=None,
                                reason=None,
                                nodelist=None)
# How often to query pending job count (cosmetic UX only).
_PENDING_COUNT_INTERVAL_SECONDS = 30

# Snippet appended to ~/.profile so interactive SSH (Dropbear) login shells
# source ~/.bashrc. Login shells source ~/.profile but never ~/.bashrc, and on
# podman-hpc we bind-mount a fresh dir as /root, which shadows the image's
# default ~/.profile that normally bridges to ~/.bashrc on Debian/Ubuntu.
# Without this, conda init, the sudo alias, and any user customizations written
# to ~/.bashrc are silently ignored over SSH. Guarded so it is a no-op under
# non-bash login shells and when ~/.bashrc does not exist.
_SOURCE_BASHRC_FROM_PROFILE = (
    'if [ -n "$BASH_VERSION" ] && [ -f ~/.bashrc ]; then . ~/.bashrc; fi')

# sbatch options that SkyPilot controls and must not be overridden by users.
# These are either set dynamically based on the resource spec, or are required
# for SkyPilot's job lifecycle management.
_SBATCH_PROTECTED_OPTIONS = frozenset({
    'job-name',
    'output',
    'error',
    'nodes',
    'wait-all-nodes',
    'no-requeue',
    'cpus-per-task',
    'mem',
    'gres',
    'partition',
    # Note: --time is intentionally NOT protected. SkyPilot does not
    # set it itself, and clusters with QoS MaxWall require users to
    # specify it. Users set it via sbatch_options.time in config.
})


def _build_custom_sbatch_directives(sbatch_options: Dict[str, Any]) -> str:
    """Build #SBATCH directive lines from user-supplied sbatch_options.

    Args:
        sbatch_options: Dict mapping sbatch option names to values.

    Returns:
        A string of #SBATCH directives, one per line. Protected options
        managed by SkyPilot are skipped with a warning.
    """
    if not sbatch_options:
        return ''

    # Normalize: replace underscores with hyphens (sbatch uses hyphens).
    normalized = {k.replace('_', '-'): v for k, v in sbatch_options.items()}

    # Warn and skip protected options.
    conflicting = set(normalized.keys()) & _SBATCH_PROTECTED_OPTIONS
    if conflicting:
        logger.warning(
            f'{colorama.Fore.YELLOW}Ignoring protected sbatch options '
            f'managed by SkyPilot: {sorted(conflicting)}. Remove them '
            f'from slurm.sbatch_options in ~/.sky/config.yaml.'
            f'{colorama.Style.RESET_ALL}')
        for key in conflicting:
            del normalized[key]

    # Build directive lines.
    lines = []
    for key in sorted(normalized):
        value = normalized[key]
        if value is None or value is False:
            continue
        # Defense in depth: schema validation rejects newlines, but
        # guard here too to prevent script injection.
        str_value = str(value)
        if '\n' in key or '\n' in str_value:
            raise ValueError(
                f'Newline characters are not allowed in sbatch options: '
                f'{key!r}={str_value!r}')
        if value is True:
            lines.append(f'#SBATCH --{key}')
        else:
            lines.append(f'#SBATCH --{key}={value}')
    if not lines:
        return ''
    # Prefix with newline so it slots in after other directives
    # in the provision script f-string.
    return '\n' + '\n'.join(lines)


def _poll_sleep(poll_interval: float) -> None:
    """Sleep for the poll interval with jitter to avoid thundering herd."""
    jitter = random.uniform(0, poll_interval * 0.2)
    time.sleep(poll_interval + jitter)


def _wait_for_job_nodes(
    tracker: 'slurm.SlurmJobInfo',
    client: 'slurm.SlurmClient',
    job_id: str,
    timeout: int,
    partition: str,
    on_pending: Callable[[str, Optional[str], Optional[int]], None],
    poll_interval: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    sbatch_log_dir: Optional[str] = None,
) -> None:
    """Wait for a Slurm job to have nodes allocated.

    Args:
        tracker: SlurmJobInfo cache for job state queries.
        client: SlurmClient for pending job count (different scope).
        job_id: The Slurm job ID.
        timeout: Maximum time to wait in seconds. If negative, wait
            indefinitely.
        partition: Optional partition name for querying pending job count.
        on_pending: Optional callback invoked when the job is pending or
            configuring. Called with (state, reason, pending_count) where
            reason and pending_count may be None.
        poll_interval: Seconds between squeue polls. Defaults to
            _DEFAULT_POLL_INTERVAL_SECONDS.
        sbatch_log_dir: If set, on failure try to read the sbatch
            output log from this directory and include it in the
            error message.
    """

    def _get_sbatch_log_tail() -> str:
        """Try to fetch the last lines of the sbatch output log."""
        if sbatch_log_dir is None:
            return ''
        log_path = _sbatch_log_path(sbatch_log_dir, job_id)
        try:
            content = client.read_file(log_path)
            if content:
                return f'\n--- sbatch output (last lines) ---\n{content}'
        except Exception:  # pylint: disable=broad-except
            pass
        return ''

    start_time = time.time()
    last_state = None
    last_pending_count_time = 0.0

    while timeout < 0 or time.time() - start_time < timeout:
        tracker.poll()
        info = tracker.job_info(job_id)

        state = info.state if info is not None else None
        if state != last_state:
            logger.debug(f'Job {job_id} state: {state}')
            last_state = state

        if state is None:
            # Job may not be visible in squeue immediately after
            # submission. Wait for a fresh poll before giving up.
            tracker.poll(block=True)
            info = tracker.job_info(job_id)
            if info is None:
                raise RuntimeError(f'Job {job_id} not found. It may have been '
                                   f'cancelled or failed.'
                                   f'{_get_sbatch_log_tail()}')
            state = info.state

        if state in ('COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT'):
            raise RuntimeError(f'Job {job_id} terminated with state {state} '
                               f'before nodes were allocated.'
                               f'{_get_sbatch_log_tail()}')

        if state in ('PENDING', 'CONFIGURING') and on_pending is not None:
            try:
                # Pending count is cosmetic; query it infrequently.
                pending_count: Optional[int] = None
                now = time.time()
                if (partition is not None and now - last_pending_count_time >=
                        _PENDING_COUNT_INTERVAL_SECONDS):
                    pending_count = client.get_pending_job_count(
                        partition, exclude_job_id=job_id)
                    if pending_count < 0:
                        pending_count = None
                    last_pending_count_time = now
                reason = info.reason if info is not None else None
                on_pending(state, reason, pending_count)
            except Exception as e:  # pylint: disable=broad-except
                logger.debug(f'Failed to get pending status for job '
                             f'{job_id}: {e}')

        if info is not None and info.nodelist:
            logger.debug(f'Job {job_id} has nodes allocated')
            return

        _poll_sleep(poll_interval)

    raise TimeoutError(f'Job {job_id} did not get nodes allocated within '
                       f'{timeout} seconds. Last state: {last_state}')


def _sky_cluster_home_dir(base_dir: str, cluster_name_on_cloud: str) -> str:
    """Returns the SkyPilot cluster's home directory path on the Slurm cluster.

    This path is assumed to be on a shared NFS mount accessible by all nodes.
    """
    return f'{base_dir}/.sky_clusters/{cluster_name_on_cloud}'


def _sbatch_provision_script_path(base_dir: str,
                                  cluster_name_on_cloud: str) -> str:
    """Returns the path to the sbatch provision script on the login node."""
    # Put sbatch script in $HOME instead of /tmp as there can be
    # multiple login nodes, and different SSH connections
    # can land on different login nodes.
    return os.path.join(base_dir, PROVISION_SCRIPTS_DIRECTORY_NAME,
                        f'{cluster_name_on_cloud}.sh')


def _skypilot_runtime_dir(tmpdir: Optional[str],
                          cluster_name_on_cloud: str) -> str:
    """Returns the SkyPilot runtime directory path on the Slurm cluster."""
    tmp = tmpdir if tmpdir is not None else '/tmp'
    return os.path.join(tmp, cluster_name_on_cloud)


def _enroot_container_name_global_scope(cluster_name_on_cloud: str) -> str:
    """Get enroot container name when container_scope=global."""
    # Not publicly documented, but see:
    # https://github.com/NVIDIA/pyxis/blob/fb9c2d5a08a778346dd398d670deeb5a569904e5/pyxis_slurmstepd.c#L1104
    # Added in commit:
    # https://github.com/NVIDIA/pyxis/commit/a35027cf2ffa45cf702b117d215b1240aa6de22e
    return f'pyxis_{slurm_utils.pyxis_container_name(cluster_name_on_cloud)}'


def _sbatch_keep_alive_block(
    container_image: Optional[str],
    proctrack_type: Optional[str],
    container_runtime: Optional[str],
    sky_cluster_home_dir: str,
    skypilot_runtime_dir: str,
    cluster_name_on_cloud: str,
    num_nodes: int,
) -> str:
    """Build the block that keeps the sbatch job alive.

    For most cases, this is just `sleep infinity` or `wait`.
    For podman-hpc with proctrack/cgroup, the batch step also launches
    the Skylet and Dropbear: processes started via srun steps get killed
    by cgroup cleanup, but processes started from the batch step survive
    for the lifetime of the job.

    Dropbear runs on every node so workers are reachable via
    `<cluster>-workerN` aliases. We launch it through a backgrounded
    `srun --overlap` whose payload (`exec dropbear -F`) never returns —
    the srun step therefore lives for the full job, keeping its cgroup
    open and dropbear alive on every node.
    """
    if container_image is None:
        return 'sleep infinity'
    if container_runtime != 'podman-hpc' or proctrack_type != 'cgroup':
        return 'wait'

    container_name = slurm_utils.podman_hpc_container_name(
        cluster_name_on_cloud)
    signal_file = (f'{skypilot_runtime_dir}/'
                   f'{skylet_constants.SLURM_SKYLET_START_SIGNAL}')
    # Env file written by start_skylet_on_head_node (in-container HOME=/root,
    # which is skypilot_runtime_dir on the host). It carries the heartbeat/
    # usage exports (SKYPILOT_HEARTBEAT_*, SKYPILOT_USAGE_RUN_ID) so the
    # batch-step Skylet's heartbeat matches the non-podman-hpc path. Sourced
    # with `set -a` so the exports propagate into the Skylet process.
    env_file = (f'{skypilot_runtime_dir}/'
                f'{skylet_constants.SLURM_SKYLET_ENV_FILE}')
    skylet_cmd = (
        f'source {skypilot_runtime_dir}/skypilot-runtime/bin/activate && '
        f'export HOME={sky_cluster_home_dir} && '
        f'export SKY_RUNTIME_DIR={skypilot_runtime_dir} && '
        f'set -a; [ -f {env_file} ] && . {env_file}; set +a && '
        f'python -m sky.skylet.attempt_skylet')
    auth_keys_src = f'{sky_cluster_home_dir}/.ssh/authorized_keys'
    dropbear_port = slurm_utils.PODMAN_HPC_DROPBEAR_PORT
    # `exec` makes dropbear PID 1 of the srun task so cgroup teardown
    # signals it directly when sbatch exits.
    setup_and_dropbear_cmd = (
        f'mkdir -p /root/.ssh && '
        f'cp {auth_keys_src} /root/.ssh/authorized_keys 2>/dev/null; '
        f'chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && '
        f'DROPBEAR=$(command -v dropbear) && '
        f'exec "$DROPBEAR" -F -s -R -p 127.0.0.1:{dropbear_port}')

    return (f'while [ ! -f {signal_file} ]; do sleep 1; done\n'
            f'rm -f {signal_file}\n'
            f'srun --overlap --quiet --nodes={num_nodes} '
            f'--ntasks-per-node=1 '
            f'podman-hpc exec {shlex.quote(container_name)} '
            f'bash -c {shlex.quote(setup_and_dropbear_cmd)} &\n'
            f'echo "[sbatch] Dropbear started on port {dropbear_port} '
            f'across {num_nodes} node(s)"\n'
            f'bash -c {shlex.quote(skylet_cmd)} &\n'
            f'echo "[sbatch] Skylet started from batch step on host"\n'
            'wait')


def _wait_for_job_ready(
    login_node_runner: 'command_runner.SSHCommandRunner',
    tracker: 'slurm.SlurmJobInfo',
    job_id: str,
    ready_signal: str,
    slurm_log: str,
    poll_interval: float = _DEFAULT_POLL_INTERVAL_SECONDS,
) -> None:
    """Wait for Slurm job initialization to complete.

    Polls while the job is running. Fails if:
    1. The job exits/fails (state not in PENDING/RUNNING/CONFIGURING)
    2. The ready signal file never appears
    """
    while True:
        rc, _, _ = login_node_runner.run(f'test -f {ready_signal}',
                                         require_outputs=True,
                                         stream_logs=False)
        if rc == 0:
            return

        tracker.poll()
        info = tracker.job_info(job_id)
        state = info.state if info is not None else None
        # Job states that indicate the job is still initializing
        # See: https://slurm.schedmd.com/squeue.html#SECTION_JOB-STATE-CODES
        if state not in ('PENDING', 'RUNNING', 'CONFIGURING'):
            raise RuntimeError(f'Slurm job {job_id} exited ({state}) '
                               'before initialization completed. See sbatch '
                               f'logs for details: {slurm_log}')

        _poll_sleep(poll_interval)


@timeline.event
def _create_virtual_instance(
        region: str, cluster_name: str, cluster_name_on_cloud: str,
        config: common.ProvisionConfig) -> common.ProvisionRecord:
    """Creates a Slurm virtual instance from the config.

    A Slurm virtual instance is created by submitting a long-running
    job with sbatch, to mimic a cloud VM.
    """
    provider_config = config.provider_config
    ssh_config_dict = provider_config['ssh']
    ssh_host = ssh_config_dict['hostname']
    ssh_port = int(ssh_config_dict['port'])
    ssh_user = ssh_config_dict.get('user')
    ssh_key = ssh_config_dict.get('private_key', None)
    ssh_proxy_command = ssh_config_dict.get('proxycommand', None)
    ssh_proxy_jump = ssh_config_dict.get('proxyjump', None)
    identities_only = ssh_config_dict.get('identities_only', False)
    ssh_certificate_file = ssh_config_dict.get('certificate_file', None)

    if not ssh_user:
        raise exceptions.SlurmSshSetupRequired(
            'Slurm SSH credentials have not been configured on this '
            'API server.\nPlease run: sky setup-slurm-ssh')

    partition = slurm_utils.get_partition_from_config(provider_config)

    client = slurm.SlurmClient(
        ssh_host,
        ssh_port,
        ssh_user,
        ssh_key,
        ssh_proxy_command=ssh_proxy_command,
        ssh_proxy_jump=ssh_proxy_jump,
        identities_only=identities_only,
        ssh_certificate_file=ssh_certificate_file,
    )

    slurm_cluster = slurm_utils.get_slurm_cluster_from_config(provider_config)

    proctrack_type = slurm_utils.get_proctrack_type(slurm_cluster)
    partition_info = slurm_utils.get_partition_info(slurm_cluster, partition)
    if partition_info is None:
        raise ValueError(f'Partition info for {partition} not found '
                         f'for SLURM cluster {slurm_cluster}')
    # Use the most restrictive of partition MaxTime and QOS MaxWall.
    effective_maxtime = partition_info.maxtime
    qos_max_wall = client.get_partition_qos_max_wall(partition)
    if qos_max_wall is not None:
        if effective_maxtime is None or qos_max_wall < effective_maxtime:
            effective_maxtime = qos_max_wall
    max_time = slurm_utils.format_slurm_duration(effective_maxtime)
    poll_interval: float = provider_config.get('poll_interval',
                                               _DEFAULT_POLL_INTERVAL_SECONDS)
    tracker = client.job_tracker(cluster_name_on_cloud, poll_interval)

    # COMPLETING state occurs when a job is being terminated - during this
    # phase, slurmd sends SIGTERM to tasks, waits for KillWait period, sends
    # SIGKILL if needed, runs epilog scripts, and notifies slurmctld. This
    # typically happens when a previous job with the same name is being
    # cancelled or has finished. Jobs can get stuck in COMPLETING if epilog
    # scripts hang or tasks don't respond to signals, so we wait with a
    # timeout.
    tracker.poll()
    completing = [
        j for j in tracker.jobs()
        if (tracker.job_info(j) or _EMPTY_JOB_INFO).state == 'COMPLETING'
    ]
    start_time = time.time()
    while (completing and
           time.time() - start_time < _JOB_TERMINATION_TIMEOUT_SECONDS):
        logger.debug(f'Found {len(completing)} completing jobs. '
                     f'Waiting for them to finish: {completing}')
        _poll_sleep(poll_interval)
        tracker.poll()
        completing = [
            j for j in tracker.jobs()
            if (tracker.job_info(j) or _EMPTY_JOB_INFO).state == 'COMPLETING'
        ]
    if completing:
        # TODO(kevin): Automatically handle this, following the suggestions in
        # https://slurm.schedmd.com/troubleshoot.html#completing
        raise RuntimeError(f'Found {len(completing)} jobs still in '
                           'completing state after '
                           f'{_JOB_TERMINATION_TIMEOUT_SECONDS}s. '
                           'This is typically due to non-killable processes '
                           'associated with the job.')

    # Check if job already exists — pending or running jobs for this cluster.
    existing_jobs = [
        j for j in tracker.jobs()
        if (tracker.job_info(j) or _EMPTY_JOB_INFO).state in ('PENDING',
                                                              'RUNNING')
    ]

    provision_timeout: int = provider_config['provision_timeout']
    wait_str = ('indefinitely'
                if provision_timeout < 0 else f'for {provision_timeout}s')
    logger.debug(f'Waiting {wait_str} for '
                 f'job to be allocated on partition {partition}')

    num_nodes = config.count
    last_status_msg = None

    def _on_pending(state: str, reason: Optional[str],
                    pending_count: Optional[int]) -> None:
        nonlocal last_status_msg
        del state  # unused
        parts = []
        if reason:
            parts.append(f'pending: {reason}')
        if pending_count is not None and pending_count > 0:
            word = 'other' if pending_count == 1 else 'others'
            parts.append(f'{pending_count} {word} pending')
        if parts:
            msg = f'Launching ({", ".join(parts)})'
        else:
            msg = 'Launching'
        status_msg = ux_utils.spinner_message(msg, cluster_name=cluster_name)
        if status_msg != last_status_msg:
            rich_utils.force_update_status(status_msg)
            last_status_msg = status_msg

    workdir = skypilot_config.get_effective_region_config(cloud='slurm',
                                                          region=region,
                                                          keys=('workdir',),
                                                          default_value=None)
    tmpdir = skypilot_config.get_effective_region_config(cloud='slurm',
                                                         region=region,
                                                         keys=('tmpdir',),
                                                         default_value=None)
    container_mounts_config: Optional[list] = (
        skypilot_config.get_effective_region_config(cloud='slurm',
                                                    region=region,
                                                    keys=('container_mounts',),
                                                    default_value=None))
    if existing_jobs:
        assert len(existing_jobs) == 1, (
            f'Multiple jobs found with name {cluster_name_on_cloud}: '
            f'{existing_jobs}')

        job_id = existing_jobs[0]
        logger.debug(f'Job with name {cluster_name_on_cloud} already exists '
                     f'(JOBID: {job_id})')

        # Wait for nodes to be allocated (job might be in PENDING state)
        _wait_for_job_nodes(tracker,
                            client,
                            job_id,
                            provision_timeout,
                            partition,
                            _on_pending,
                            poll_interval=poll_interval,
                            sbatch_log_dir=None)
        nodes, _ = client.get_job_nodes(job_id)
        # Reset spinner since nodes are now allocated
        rich_utils.force_update_status(
            ux_utils.spinner_message('Launching', cluster_name=cluster_name))
        return common.ProvisionRecord(provider_name='slurm',
                                      region=region,
                                      zone=partition,
                                      cluster_name=cluster_name_on_cloud,
                                      head_instance_id=slurm_utils.instance_id(
                                          job_id, nodes[0]),
                                      resumed_instance_ids=[],
                                      created_instance_ids=[])

    resources = config.node_config

    # Note: By default Slurm terminates the entire job allocation if any node
    # fails in its range of allocated nodes.
    # In the future we can consider running sbatch with --no-kill to not
    # automatically terminate a job if one of the nodes it has been
    # allocated fails.
    accelerator_type = resources.get('accelerator_type')
    accelerator_count_raw = resources.get('accelerator_count')
    try:
        accelerator_count = int(
            accelerator_count_raw) if accelerator_count_raw is not None else 0
    except (TypeError, ValueError):
        logger.warning(
            f'Invalid accelerator_count value: {accelerator_count_raw!r}. '
            'Defaulting to 0 (no accelerators).')
        accelerator_count = 0

    # To bootstrap things, we need to do it with SSHCommandRunner first.
    # SlurmCommandRunner is for after the virtual instances are created.
    login_node_runner = command_runner.SSHCommandRunner(
        (ssh_host, ssh_port),
        ssh_user,
        ssh_key,
        ssh_proxy_command=ssh_proxy_command,
        ssh_proxy_jump=ssh_proxy_jump,
        force_control_master=True,
        enable_interactive_auth=True,
        disable_identities_only=not identities_only,
        ssh_certificate_file=ssh_certificate_file,
    )
    login_node_runner.warmup_control_master()
    remote_home_dir = login_node_runner.get_remote_home_dir()

    # Fetch the remote host's environment. Needed to:
    # 1. Resolve shell variables in workdir/tmpdir/container_mounts
    # 2. Pass host env vars into the container as SKYPILOT_HOST_ENV
    remote_env = client.get_env()
    if workdir is not None:
        workdir = slurm_utils.expand_path_vars(workdir, remote_env)
    if tmpdir is not None:
        tmpdir = slurm_utils.expand_path_vars(tmpdir, remote_env)
    if workdir is not None or tmpdir is not None:
        logger.debug(f'Resolved workdir: {workdir}, tmpdir: {tmpdir}')
    resolved_container_mounts: List[str] = []
    if container_mounts_config is not None:
        for mount in container_mounts_config:
            parts = mount.split(':')
            resolved_parts = [
                slurm_utils.expand_path_vars(p, remote_env) for p in parts
            ]
            resolved_container_mounts.append(':'.join(resolved_parts))
        logger.debug(f'Resolved container_mounts: '
                     f'{resolved_container_mounts}')

    # Must be absolute — #SBATCH directives don't expand ~ or $HOME.
    sky_base_dir = workdir if workdir is not None else remote_home_dir
    assert os.path.isabs(sky_base_dir), (
        f'sky_base_dir must be absolute, got: {sky_base_dir}')
    sbatch_log_base_dir = sky_base_dir

    provision_script_path = _sbatch_provision_script_path(
        sky_base_dir, cluster_name_on_cloud)
    provision_scripts_dir = os.path.dirname(provision_script_path)

    skypilot_runtime_dir = _skypilot_runtime_dir(tmpdir, cluster_name_on_cloud)
    sky_cluster_home_dir = _sky_cluster_home_dir(sky_base_dir,
                                                 cluster_name_on_cloud)
    ready_signal = f'{sky_cluster_home_dir}/.sky_sbatch_ready'
    slurm_marker_file = (
        f'{sky_cluster_home_dir}/{slurm_utils.SLURM_MARKER_FILE}')

    container_runtime = provider_config.get('container_runtime', None)
    container_image = resources.get('image_id')
    if container_image is not None and container_runtime != 'podman-hpc':
        # For non-Docker Hub registries, pyxis/enroot requires '#' separator
        # between registry and path. See:
        # https://github.com/NVIDIA/pyxis/wiki/Usage#registry-syntax
        if container_image.endswith('.sqsh'):
            # Local .sqsh file, use path directly.
            pass
        else:
            parts = container_image.split('/', 1)
            if len(parts) > 1:
                maybe_domain, maybe_path = parts
                is_custom_registry = ('.' in maybe_domain or
                                      ':' in maybe_domain or
                                      maybe_domain == 'localhost')
                if is_custom_registry:
                    container_image = f'{maybe_domain}#{maybe_path}'
    container_name = slurm_utils.pyxis_container_name(cluster_name_on_cloud)

    # Build custom sbatch directives from user config.
    custom_sbatch_directives = _build_custom_sbatch_directives(
        resources.get('sbatch_options', {}))

    # Build the sbatch script
    gpu_directive = ''
    if accelerator_count > 0:
        if (accelerator_type is not None and
                accelerator_type.upper() != 'NONE'):
            # Typed GRES: #SBATCH --gres=gpu:<type>:<count>
            gpu_directive = (f'#SBATCH --gres=gpu:{accelerator_type}:'
                             f'{accelerator_count}')
        else:
            # GRES without GPU type: #SBATCH --gres=gpu:<count>
            gpu_directive = f'#SBATCH --gres=gpu:{accelerator_count}'

    # Pull and migrate the container image now, from the login node,
    # before we build or submit the sbatch script. This is single-writer
    # by construction (one machine, one process), which avoids the
    # concurrent-migrate race that corrupts the shared squashfs when the
    # same image is migrated from multiple compute nodes at once.
    # Path to a crun OCI runtime used to preserve the user's supplementary
    # groups inside podman-hpc containers (see _ensure_crun). None means no
    # crun is available and podman-hpc falls back to runc.
    crun_path: Optional[str] = None
    if container_image is not None and container_runtime == 'podman-hpc':
        _prepare_container_image_on_login_node(
            login_node_runner,
            container_image,
            provider_config.get('docker_login_config'),
        )
        crun_path = _ensure_crun(login_node_runner, f'{sky_base_dir}/.sky_bin')

    # Build container initialization block if container image specified
    container_block = ''
    if container_image is not None:
        host_ccache_dir = '/tmp/ccache_$(id -u)'
        container_ccache_dir = '/var/cache/ccache'
        mount_paths = [
            f'{remote_home_dir}:{remote_home_dir}',
            f'{host_ccache_dir}:{container_ccache_dir}',
            # Mount the runtime dir so host and container share the
            # same DB, venv, and Skylet state (host /tmp is not
            # visible inside the container by default).
            f'{skypilot_runtime_dir}:{skypilot_runtime_dir}',
        ]
        if container_runtime == 'podman-hpc':
            # Mount the runtime dir as /root so HOME=/root is ephemeral
            # (node-local /tmp). Only sky_logs is on NFS so the API
            # server can read logs from the login node. sky_workdir and
            # sky_templates are rsynced/copied per-node and don't need
            # NFS — they live ephemerally under /root.
            mount_paths += [
                f'{skypilot_runtime_dir}:/root',
            ]
        # When workdir differs from remote_home_dir (e.g. workdir is on
        # NFS at /home/ubuntu while $HOME is /home_local/ubuntu), mount
        # it so the container can access sky_cluster_home_dir.
        if workdir is not None and workdir != remote_home_dir:
            mount_paths.append(f'{workdir}:{workdir}')
        # User-configured container mounts from ~/.sky/config.yaml.
        mount_paths.extend(resolved_container_mounts)
        # Add sudo alias to bashrc since we're already root in the container.
        # This allows scripts with 'sudo' commands to work without modification.
        # For containers, ~ is /root which is isolated inside the container,
        # so modifying bashrc doesn't affect non-containerized sessions.
        if container_runtime == 'podman-hpc':
            # Podman-HPC uses a persistent named container, so
            # packages installed here are retained for exec calls.
            # Allow apt-get update to fail partially — some HTTPS
            # repos may be unreachable on HPC networks.
            container_init_script = f"""\
set -e
echo "[container-init] Starting..."
INIT_START=$SECONDS
# Symlink sky_logs into /root so logs land on NFS where the API
# server can read them. A bind mount would fail here because the
# squashfs overlay is read-only (runc can't mkdir the mountpoint).
ln -sfn {sky_cluster_home_dir}/sky_logs /root/sky_logs
# Skip apt-get if all required binaries are already in the image.
if command -v rsync >/dev/null 2>&1 && \
   command -v curl >/dev/null 2>&1 && \
   command -v git >/dev/null 2>&1 && \
   command -v wget >/dev/null 2>&1 && \
   command -v fusermount >/dev/null 2>&1; then
  echo "[container-init] All packages already present, skipping apt-get"
else
  apt-get update || echo "[container-init] WARNING: apt-get update had errors (continuing)"
  apt-get install -y ca-certificates rsync curl git wget fuse
fi
# Persist the container's PATH and LD_LIBRARY_PATH for Dropbear SSH
# sessions. Dropbear starts login shells which source .profile (not
# .bashrc). Without this, Dockerfile ENV vars like /usr/local/bin in
# PATH and CUDA library paths would be missing.
echo "export PATH=\\"$PATH\\"" >> ~/.profile
# Include /usr/lib64 for NVIDIA driver libs (libcuda.so) mounted
# at runtime by --gpu, which aren't in the Dockerfile's LD_LIBRARY_PATH.
echo "export LD_LIBRARY_PATH=\\"/usr/lib64:$LD_LIBRARY_PATH\\"" >> ~/.profile
# sudo is not available in rootless containers; alias it to no-op.
echo 'alias sudo=""' >> ~/.profile
echo "[container-init] Done in $((SECONDS - INIT_START))s"
"""
        else:
            # Pyxis containers persist via :create/:exec, so packages
            # installed here are retained for subsequent srun calls.
            container_init_script = """\
set -e
echo "[container-init] Starting..."
INIT_START=$SECONDS
apt-get update
apt-get install -y ca-certificates rsync curl git wget fuse
echo 'alias sudo=""' >> ~/.bashrc
echo "[container-init] Packages installed in $((SECONDS - INIT_START))s"
"""
        container_marker_file = (f'{sky_cluster_home_dir}/'
                                 f'{slurm_utils.SLURM_CONTAINER_MARKER_FILE}')
        container_init_done_dir = (
            f'{sky_cluster_home_dir}/.sky_container_init_done')
        # Run container init, touch per-node "done" marker, then sleep infinity
        # to keep container running. Use --overlap so subsequent sruns can share
        # the allocation. Background with & so sbatch continues.
        container_cmd = shlex.quote(
            f'{container_init_script}'
            f'touch {container_init_done_dir}/$SLURM_PROCID && sleep infinity')

        if container_runtime == 'podman-hpc':
            # Podman-HPC: image was already pulled and migrated to shared
            # scratch on the login node (see _prepare_container_image_on_
            # login_node above). Workers consume the squashfs directly via
            # the read-only image store; no per-node pull or migrate
            # needed.
            podman_container_name = slurm_utils.podman_hpc_container_name(
                cluster_name_on_cloud)
            podman_mount_args = ' '.join(f'-v {m}' for m in mount_paths)
            # Preserve the user's supplementary groups inside the container
            # so group-owned shared dirs (e.g. a Lustre /projects tree,
            # typically mode 2770 owned by a project group) are accessible.
            # Rootless podman otherwise drops them and only uid-owned paths
            # (e.g. /scratch) work. keep-groups requires crun; under runc it
            # is a silent no-op, so it is always safe to request.
            #
            # Resolve the crun runtime on the COMPUTE node at run time: the
            # sbatch batch step runs on a compute node and the allocation is
            # homogeneous. Prefer a compute-local crun, else fall back to the
            # binary _ensure_crun placed on shared NFS (crun_fallback).
            #
            # When a fallback is set the binary definitely exists (it was
            # downloaded + checksum-verified + exec-tested on the login node),
            # but it may have JUST been written to NFS and not yet be visible
            # on this compute node -- propagation lag, or a stale negative
            # dcache entry from a prior lookup. A one-shot `[ -x ]` then races
            # and silently falls back to runc, which drops supplementary
            # groups. So force an NFS revalidation (an `ls` of the parent dir
            # busts a negative dentry cache) and bounded-wait for it. An empty
            # fallback (no crun at all) leaves $_sky_crun empty, the loop is
            # skipped, and podman-hpc degrades to runc rather than
            # hard-failing. $_sky_crun_rt is left UNQUOTED in the run command
            # below so it word-splits into "--runtime <path>".
            # shlex.quote('') -> '' so a None crun_path yields `echo ''`.
            crun_fallback = shlex.quote(crun_path or '')
            podman_group_args = '$_sky_crun_rt --group-add keep-groups'
            container_block = (
                f'CONTAINER_START=$SECONDS\n'
                f'_sky_crun="$(command -v crun 2>/dev/null || '
                f'echo {crun_fallback})"\n'
                f'_sky_crun_rt=""\n'
                f'if [ -n "$_sky_crun" ]; then _i=0; '
                f'while [ "$_i" -lt 30 ]; do '
                f'ls "$(dirname "$_sky_crun")" >/dev/null 2>&1 || true; '
                f'if [ -x "$_sky_crun" ]; then '
                f'_sky_crun_rt="--runtime $_sky_crun"; break; fi; '
                f'sleep 1; _i=$((_i + 1)); done; fi\n'
                f'srun --nodes={num_nodes} mkdir -p {host_ccache_dir}\n'
                f'rm -rf {container_init_done_dir}\n'
                f'mkdir -p {container_init_done_dir}\n'
                f'echo "[container] Initializing on all nodes"\n'
                # NOTE: On Cray Slingshot, --overlap srun steps fail with
                # "Error configuring interconnect" when an --exclusive
                # sibling step is already holding the allocation (see
                # SlurmCodeGen setup srun, which uses --network=no_vni for
                # this reason). This srun runs at cluster provision time
                # before any --exclusive step exists, so it works as-is. If
                # we ever start launching --exclusive steps before/alongside
                # this one, add --network=no_vni here too (same applies to
                # the Dropbear srun below and _run_via_srun in
                # command_runner.py).
                f'srun --overlap --kill-on-bad-exit '
                f'{"--label " if num_nodes > 1 else ""}--unbuffered '
                f'--nodes={num_nodes} --ntasks-per-node=1 '
                f'podman-hpc run --gpu '
                f'{podman_group_args} '
                # Use podman's name-only --env form so SLURM_PROCID is
                # copied from the per-task env srun sets, not expanded
                # by the outer batch-step shell (which would always be
                # 0). Matches the wildcard env trick used by the codegen
                # for run-time exec.
                f'--env SLURM_PROCID '
                f'--env SKYPILOT_NFS_HOME={remote_home_dir} '
                # Set LD_LIBRARY_PATH so non-login shells (e.g.
                # `bash -c` from `podman-hpc exec`) can find
                # libcuda.so.1 (mounted at /usr/lib64 by --gpu) and
                # CUDA toolkit libs. Login shells get the image's own
                # value via /root/.profile. --env-merge would be ideal
                # but podman's expander is buggy (${VAR:+...} always
                # empty, ${VAR} leaves a CWD-searching trailing colon).
                f'--env LD_LIBRARY_PATH=/usr/lib64:/usr/local/cuda/lib64 '
                f'--name {shlex.quote(podman_container_name)} '
                f'--replace '
                f'{podman_mount_args} '
                f'{shlex.quote(container_image)} '
                f'bash -c {container_cmd} &\n'
                f'CONTAINER_PID=$!\n'
                f'while true; do\n'
                f'  num_ready=$(ls -1 {container_init_done_dir} '
                f'2>/dev/null | wc -l)\n'
                f'  if [ "$num_ready" -ge "{num_nodes}" ]; then\n'
                f'    break\n'
                f'  fi\n'
                f'  if ! kill -0 $CONTAINER_PID 2>/dev/null; then\n'
                f'    echo "[container] ERROR: '
                f'Container initialization failed."\n'
                f'    echo "[container] Only $num_ready of {num_nodes}'
                f' node(s) completed initialization."\n'
                f'    wait $CONTAINER_PID\n'
                f'    exit $?\n'
                f'  fi\n'
                f'  sleep 1\n'
                f'done\n'
                f'echo "[container] Ready in '
                f'$((SECONDS - CONTAINER_START))s"\n'
                f'echo {shlex.quote(container_image)} > '
                f'{container_marker_file}\n'
                # Append SKY_RUNTIME_DIR and UV_CACHE_DIR to .profile.
                # Container init already wrote PATH/LD_LIBRARY_PATH inside
                # the container. We write from the host side because
                # remote_home_dir is a Python variable not available inside
                # the container init script.
                # /root inside the container = skypilot_runtime_dir on host.
                f'echo "export SKY_RUNTIME_DIR={skypilot_runtime_dir}" '
                f'>> {skypilot_runtime_dir}/.profile\n'
                f'echo "export UV_CACHE_DIR='
                f'{remote_home_dir}/.cache/uv" '
                f'>> {skypilot_runtime_dir}/.profile\n'
                f'echo "export SKYPILOT_NFS_HOME='
                f'{remote_home_dir}" '
                f'>> {skypilot_runtime_dir}/.profile\n'
                # Write the host environment as JSON to a file, then
                # have .profile export it. This makes host vars like
                # $PROJECTDIR available inside the container via:
                #   import json, os
                #   host = json.loads(os.environ['SKYPILOT_HOST_ENV'])
                f'echo {shlex.quote(json.dumps(remote_env))} '
                f'> {skypilot_runtime_dir}/.host_env.json\n'
                f'echo \'export SKYPILOT_HOST_ENV='
                f'$(cat /root/.host_env.json)\' '
                f'>> {skypilot_runtime_dir}/.profile\n'
                # Bridge ~/.profile -> ~/.bashrc for interactive SSH login
                # shells (Dropbear). Appended last so the SkyPilot env above
                # is set before ~/.bashrc (conda init, sudo alias, user
                # customizations) runs and can build on / override it.
                f'echo {shlex.quote(_SOURCE_BASHRC_FROM_PROFILE)} '
                f'>> {skypilot_runtime_dir}/.profile\n'
                f'touch {ready_signal}')
        else:
            # Pyxis/Enroot: create a persistent named container, then
            # reattach via :exec on subsequent srun calls.
            # Note: /dev/shm is NOT mounted here because enroot handles it:
            # - If ENROOT_RESTRICT_DEV is set: /dev is restricted but
            #   /dev/shm is explicitly mounted by the 10-devices.sh hook
            # - If ENROOT_RESTRICT_DEV is unset: /dev is not restricted, so
            #   /dev/shm is inherited from the host
            # See:
            # https://github.com/NVIDIA/enroot/blob/main/conf/hooks/10-devices.sh
            container_mounts = ','.join(mount_paths)
            container_block = (
                f'srun --nodes={num_nodes} mkdir -p {host_ccache_dir}\n'
                f'CONTAINER_START=$SECONDS\n'
                f'echo "[container] Initializing {container_name} '
                f'on all nodes"\n'
                f'rm -rf {container_init_done_dir}\n'
                f'mkdir -p {container_init_done_dir}\n'
                f'srun --overlap --kill-on-bad-exit '
                f'{"--label " if num_nodes > 1 else ""}--unbuffered '
                f'--nodes={num_nodes} --ntasks-per-node=1 '
                f'--container-image={shlex.quote(container_image)} '
                f'--container-name={shlex.quote(container_name)}:create '
                f'--container-mounts="{container_mounts}" '
                f'--container-remap-root '
                f'--no-container-mount-home '
                f'--container-writable '
                f'bash -c {container_cmd} &\n'
                f'CONTAINER_PID=$!\n'
                f'while true; do\n'
                f'  num_ready=$(ls -1 {container_init_done_dir} '
                f'2>/dev/null | wc -l)\n'
                f'  if [ "$num_ready" -ge "{num_nodes}" ]; then\n'
                f'    break\n'
                f'  fi\n'
                f'  if ! kill -0 $CONTAINER_PID 2>/dev/null; then\n'
                f'    echo "[container] ERROR: '
                f'Container initialization failed."\n'
                f'    echo "[container] Only $num_ready of {num_nodes}'
                f' node(s) completed initialization."\n'
                f'    wait $CONTAINER_PID\n'
                f'    exit $?\n'
                f'  fi\n'
                f'  sleep 1\n'
                f'done\n'
                f'echo "[container] Ready in '
                f'$((SECONDS - CONTAINER_START))s"\n'
                f'touch {container_marker_file} {ready_signal}')

    # Read the SkyPilot public key so we can write it to authorized_keys
    # on the compute node. This is needed for SSH proxy (Dropbear) auth.
    skypilot_private_key = config.authentication_config.get('ssh_private_key')
    authorized_keys_block = ''
    if skypilot_private_key:
        pub_key_path = f'{skypilot_private_key}.pub'
        try:
            with open(os.path.expanduser(pub_key_path), 'r',
                      encoding='utf-8') as f:
                skypilot_public_key = f.read().strip()
            # Write to the host user's authorized_keys (for non-container
            # sshd) and to the sky cluster home dir (where the batch step
            # can copy it into /root/.ssh/ for Dropbear).
            quoted_key = shlex.quote(skypilot_public_key)
            authorized_keys_block = (
                f'USER_HOME=$(getent passwd {ssh_user} '
                f'| cut -d: -f6) && '
                f'mkdir -p "$USER_HOME/.ssh" && '
                f'echo {quoted_key} '
                f'>> "$USER_HOME/.ssh/authorized_keys" && '
                f'chmod 700 "$USER_HOME/.ssh" && '
                f'chmod 600 "$USER_HOME/.ssh/authorized_keys" && '
                f'mkdir -p {sky_cluster_home_dir}/.ssh && '
                f'echo {quoted_key} '
                f'>> {sky_cluster_home_dir}/.ssh/authorized_keys && '
                f'chmod 700 {sky_cluster_home_dir}/.ssh && '
                f'chmod 600 {sky_cluster_home_dir}/.ssh/authorized_keys')
        except FileNotFoundError:
            logger.warning(f'SkyPilot public key not found at {pub_key_path}.'
                           ' SSH proxy may not work.')

    # By default stdout and stderr will be written to $HOME/slurm-%j.out
    # (because we invoke sbatch from $HOME). Redirect elsewhere to not pollute
    # the home directory.
    mem_directive = ''
    if (resources.get('memory') is not None and float(resources['memory']) > 0):
        # Memory is in MB to support fractional GB values (e.g. 0.5GB ->
        # 512M), since Slurm's --mem requires integer values per unit.
        # Slurm's M suffix means MiB (1G = 1024M), matching SkyPilot's
        # GB convention.
        mem_in_mb = int(float(resources['memory']) * 1024)
        mem_directive = f'#SBATCH --mem={mem_in_mb}M\n'
    # pylint: disable=line-too-long
    # fmt: off
    provision_script = f"""\
#!/bin/bash
#SBATCH --job-name={cluster_name_on_cloud}
#SBATCH --output={_sbatch_log_path(sbatch_log_base_dir, '%j')}
#SBATCH --error={_sbatch_log_path(sbatch_log_base_dir, '%j')}
#SBATCH --nodes={num_nodes}
#SBATCH --time={max_time}
#SBATCH --wait-all-nodes=1
# Let the job be terminated rather than requeued implicitly.
#SBATCH --no-requeue
{f'#SBATCH --cpus-per-task={int(resources["cpus"])}' + chr(10) if resources.get("cpus") is not None else ''}\
{mem_directive}{gpu_directive}{custom_sbatch_directives}

# Cleanup function to remove cluster dirs on job termination.
cleanup() {{
    saved_exit=$?
    # The Skylet is daemonized, so it is not automatically terminated when
    # the Slurm job is terminated, we need to kill it manually.
    echo "Terminating Skylet..."
    if [ -f "{skypilot_runtime_dir}/.sky/skylet_pid" ]; then
        kill $(cat "{skypilot_runtime_dir}/.sky/skylet_pid") 2>/dev/null || true
    fi
    echo "Cleaning up sky directories..."
    # Remove the per-node enroot container, if it exists.
    # This is only needed when container_scope=global.
    # When container_scope=job, named containers are removed automatically
    # at the end of the Slurm job, see: https://github.com/NVIDIA/pyxis/wiki/Setup#slurm-epilog
    srun --nodes={num_nodes} --ntasks-per-node=1 enroot remove -f {shlex.quote(_enroot_container_name_global_scope(cluster_name_on_cloud))} 2>/dev/null || true
    # Remove podman-hpc container, if it exists.
    srun --nodes={num_nodes} --ntasks-per-node=1 podman-hpc rm -f {shlex.quote(slurm_utils.podman_hpc_container_name(cluster_name_on_cloud))} 2>/dev/null || true
    # Clean up sky runtime directory on each node. Files created
    # inside the rootless podman container (e.g. /root/.uv/python/*)
    # are owned by a host subuid that the user can't rm directly,
    # so we run rm inside `podman-hpc unshare` (which maps the
    # current user back to uid 0 within their subuid range), and
    # fall back to plain rm for non-podman-hpc paths.
    # NOTE: We can do this because --nodes for both this srun and the
    # sbatch is the same number. Otherwise, there are no guarantees
    # that this srun will run on the same subset of nodes as the srun
    # that created the sky directories.
    srun --nodes={num_nodes} bash -c '\
        if command -v podman-hpc >/dev/null 2>&1; then \
            podman-hpc unshare rm -rf {skypilot_runtime_dir} 2>/dev/null || \
                rm -rf {skypilot_runtime_dir} 2>/dev/null || true; \
        else \
            rm -rf {skypilot_runtime_dir} 2>/dev/null || true; \
        fi'
    rm -rf {sky_cluster_home_dir}
    exit $saved_exit
}}
# Run cleanup on any exit, including container init failures.
trap cleanup EXIT
# On SIGTERM (job cancellation via scancel), exit 0 so cleanup treats
# it as a graceful shutdown rather than propagating an error code.
trap 'exit 0' TERM

# Create sky home directory and subdirectories for the cluster.
mkdir -p {sky_cluster_home_dir}/sky_logs {sky_cluster_home_dir}/sky_workdir {sky_cluster_home_dir}/sky_templates {sky_cluster_home_dir}/.sky
# Remove stale ready signal from a previous job on the same cluster name.
# Without this, _wait_for_job_ready finds the old file and returns before
# the container is actually initialized.
rm -f {ready_signal}
# Clean any leftover runtime dir from a previous job on the same node
# (e.g. a zombie job whose cleanup trap never ran), then recreate it.
# This prevents stale miniconda/venv dirs from breaking setup.
# Files created inside a rootless podman container are owned by a host
# subuid the user can't rm directly, so we use `podman-hpc unshare`
# (which maps the user back to uid 0 within their subuid range) and
# fall back to plain rm for non-podman-hpc paths.
srun --nodes={num_nodes} bash -c '\
    if command -v podman-hpc >/dev/null 2>&1; then \
        podman-hpc unshare rm -rf {skypilot_runtime_dir} 2>/dev/null || \
            rm -rf {skypilot_runtime_dir} 2>/dev/null || true; \
    else \
        rm -rf {skypilot_runtime_dir} 2>/dev/null || true; \
    fi'
# Create sky runtime directory on each node, including .sky/sky_app
# which is needed under the runtime dir for podman-hpc (where the
# runtime dir is mounted as /root inside the container).
srun --nodes={num_nodes} mkdir -p {skypilot_runtime_dir}/.sky/sky_app
# Set up authorized_keys for SSH proxy (Dropbear) authentication.
{authorized_keys_block}
# Marker file to indicate we're in a Slurm cluster.
touch {slurm_marker_file}
# Store proctrack type for task executor to read.
echo '{proctrack_type or "unknown"}' > {sky_cluster_home_dir}/{skylet_constants.SLURM_PROCTRACK_TYPE_FILE}
# Suppress login messages.
touch {sky_cluster_home_dir}/.hushlogin
{container_block}
{f'touch {ready_signal}' if container_image is None else ''}
{_sbatch_keep_alive_block(container_image, proctrack_type, container_runtime,
                          sky_cluster_home_dir, skypilot_runtime_dir,
                          cluster_name_on_cloud, num_nodes)}
"""
    # fmt: on
    # pylint: enable=line-too-long

    cmd = f'mkdir -p {provision_scripts_dir}'
    rc, stdout, stderr = login_node_runner.run(cmd,
                                               require_outputs=True,
                                               stream_logs=False)
    subprocess_utils.handle_returncode(
        rc,
        cmd,
        'Failed to create provision scripts directory on login node.',
        stderr=f'{stdout}\n{stderr}')
    # Rsync the provision script to the login node
    with tempfile.NamedTemporaryFile(  # type: ignore[assignment]
            mode='w', suffix='.sh', delete=True) as f:
        f.write(provision_script)
        f.flush()
        src_path = f.name
        tgt_path = provision_script_path
        login_node_runner.rsync(src_path, tgt_path, up=True, stream_logs=False)

    job_id = client.submit_job(partition, cluster_name_on_cloud, tgt_path)
    logger.debug(f'Successfully submitted Slurm job {job_id} to partition '
                 f'{partition} for cluster {cluster_name_on_cloud} '
                 f'with {num_nodes} nodes')

    _wait_for_job_nodes(tracker,
                        client,
                        job_id,
                        provision_timeout,
                        partition,
                        _on_pending,
                        poll_interval=poll_interval,
                        sbatch_log_dir=sbatch_log_base_dir)
    nodes, _ = client.get_job_nodes(job_id)
    # Reset spinner since nodes are now allocated
    rich_utils.force_update_status(
        ux_utils.spinner_message('Launching', cluster_name=cluster_name))
    created_instance_ids = [
        slurm_utils.instance_id(job_id, node) for node in nodes
    ]

    # No timeout for job initialization: once nodes are allocated, the
    # provision has effectively succeeded. Container image pulls and
    # package installation can take a long time for large images, and
    # should not be subject to the provision timeout (which is meant for
    # the Slurm scheduler queue, not for container setup).

    # Wait for the sbatch script to create the cluster's sky directories,
    # to avoid a race condition where post-provision commands try to
    # access the directories before they are created.
    slurm_log = _sbatch_log_path(sbatch_log_base_dir, job_id)

    # Stream logs in background thread for visibility if debug mode
    if env_options.Options.SHOW_DEBUG_INFO.get():

        def _stream_logs():
            login_node_runner.run(f'tail -f {slurm_log} 2>/dev/null',
                                  require_outputs=False,
                                  stream_logs=True)

        log_thread = threading.Thread(target=_stream_logs, daemon=True)
        log_thread.start()

    try:
        _wait_for_job_ready(
            login_node_runner,
            tracker,
            job_id,
            ready_signal,
            slurm_log,
            poll_interval=poll_interval,
        )
    except (RuntimeError, exceptions.CommandError) as e:
        _, stdout, _ = login_node_runner.run(f'cat {slurm_log} 2>/dev/null',
                                             require_outputs=True,
                                             stream_logs=False)
        if stdout:
            logger.error(f'=== Slurm job logs ({slurm_log}) ===\n'
                         f'{stdout}'
                         f'=== End of Slurm job logs ===')
        raise e

    return common.ProvisionRecord(provider_name='slurm',
                                  region=region,
                                  zone=partition,
                                  cluster_name=cluster_name_on_cloud,
                                  head_instance_id=created_instance_ids[0],
                                  resumed_instance_ids=[],
                                  created_instance_ids=created_instance_ids)


@common_utils.retry
def query_instances(
    cluster_name: str,
    cluster_name_on_cloud: str,
    provider_config: Optional[Dict[str, Any]] = None,
    non_terminated_only: bool = True,
    retry_if_missing: bool = False,
) -> Dict[str, Tuple[Optional[status_lib.ClusterStatus], Optional[str]]]:
    """See sky/provision/__init__.py"""
    del cluster_name, retry_if_missing  # Unused for Slurm
    assert provider_config is not None, (cluster_name_on_cloud, provider_config)

    ssh_config_dict = provider_config['ssh']
    ssh_host = ssh_config_dict['hostname']
    ssh_port = int(ssh_config_dict.get('port', 22))
    ssh_user = ssh_config_dict.get('user')
    ssh_key = ssh_config_dict.get('private_key', None)
    ssh_proxy_command = ssh_config_dict.get('proxycommand', None)
    ssh_proxy_jump = ssh_config_dict.get('proxyjump', None)
    identities_only = ssh_config_dict.get('identities_only', False)
    ssh_certificate_file = ssh_config_dict.get('certificate_file', None)

    client = slurm.SlurmClient(
        ssh_host,
        ssh_port,
        ssh_user,
        ssh_key,
        ssh_proxy_command=ssh_proxy_command,
        ssh_proxy_jump=ssh_proxy_jump,
        identities_only=identities_only,
        ssh_certificate_file=ssh_certificate_file,
    )

    # Map Slurm job states to SkyPilot ClusterStatus
    # Slurm states:
    # https://slurm.schedmd.com/squeue.html#SECTION_JOB-STATE-CODES
    # TODO(kevin): Include more states here.
    status_map = {
        'PENDING': status_lib.ClusterStatus.INIT,
        'RUNNING': status_lib.ClusterStatus.UP,
        'COMPLETING': status_lib.ClusterStatus.UP,
        'COMPLETED': None,
        'CANCELLED': None,
        # NOTE: Jobs that get cancelled (from sky down) will go to failed state
        # with the reason 'NonZeroExitCode' and remain in the squeue output for
        # a while.
        'FAILED': None,
        'NODE_FAIL': None,
    }

    tracker = client.job_tracker(cluster_name_on_cloud)
    tracker.poll()

    statuses: Dict[str, Tuple[Optional[status_lib.ClusterStatus],
                              Optional[str]]] = {}
    for job_id_str in tracker.jobs():
        info = tracker.job_info(job_id_str)
        if info is None:
            continue
        sky_status = status_map.get(info.state) if info.state else None

        if info.state in ('PENDING', 'FAILED', 'NODE_FAIL', 'CANCELLED',
                          'COMPLETED'):
            if non_terminated_only and sky_status is None:
                # TODO(kevin): For better UX, we should also find out
                # which node(s) exactly that failed if it's a node_fail
                # state.
                logger.debug(f'Job {info.job_id} is terminated, but '
                             'query_instances is called with '
                             f'non_terminated_only=True. '
                             f'State: {info.state}, '
                             f'Reason: {info.reason}')
                continue
            statuses[info.job_id] = (sky_status, info.reason)
        else:
            try:
                nodes, _ = client.get_job_nodes(info.job_id)
            except RuntimeError:
                # Race: job terminated between poll() and get_job_nodes().
                # Treat as terminated — the next poll will see the final state.
                logger.debug(
                    f'Job {info.job_id} has no nodes (likely just terminated)')
                continue
            for node in nodes:
                instance_id = slurm_utils.instance_id(info.job_id, node)
                statuses[instance_id] = (sky_status, None)

    # TODO(kevin): Query sacct too to get more historical job info.
    # squeue only includes completed jobs that finished in the last
    # MinJobAge seconds (default 300s). Or could be earlier if it
    # reaches MaxJobCount first (default 10_000).

    return statuses


def run_instances(region: str, cluster_name: str, cluster_name_on_cloud: str,
                  config: common.ProvisionConfig) -> common.ProvisionRecord:
    """Run instances for the given cluster (Slurm in this case)."""
    return _create_virtual_instance(region, cluster_name, cluster_name_on_cloud,
                                    config)


def wait_instances(region: str, cluster_name_on_cloud: str,
                   state: Optional[status_lib.ClusterStatus]) -> None:
    """See sky/provision/__init__.py"""
    del region, cluster_name_on_cloud, state
    # We already wait for the instances to be running in run_instances.
    # So we don't need to wait here.


def get_cluster_info(
        region: str,
        cluster_name_on_cloud: str,
        provider_config: Optional[Dict[str, Any]] = None) -> common.ClusterInfo:
    assert provider_config is not None, cluster_name_on_cloud

    # The SSH host is the remote machine running slurmctld daemon.
    # Cross-cluster operations are supported by interacting with
    # the current controller. For details, please refer to
    # https://slurm.schedmd.com/multi_cluster.html.
    ssh_config_dict = provider_config['ssh']
    ssh_host = ssh_config_dict['hostname']
    ssh_port = int(ssh_config_dict.get('port', 22))
    ssh_user = ssh_config_dict.get('user')
    ssh_key = ssh_config_dict.get('private_key', None)
    ssh_proxy_command = ssh_config_dict.get('proxycommand', None)
    ssh_proxy_jump = ssh_config_dict.get('proxyjump', None)
    identities_only = ssh_config_dict.get('identities_only', False)
    ssh_certificate_file = ssh_config_dict.get('certificate_file', None)

    client = slurm.SlurmClient(
        ssh_host,
        ssh_port,
        ssh_user,
        ssh_key,
        ssh_proxy_command=ssh_proxy_command,
        ssh_proxy_jump=ssh_proxy_jump,
        identities_only=identities_only,
        ssh_certificate_file=ssh_certificate_file,
    )

    # Find running job for this cluster
    tracker = client.job_tracker(cluster_name_on_cloud)
    tracker.poll()
    running_jobs = [
        j for j in tracker.jobs()
        if (tracker.job_info(j) or _EMPTY_JOB_INFO).state == 'RUNNING'
    ]

    if not running_jobs:
        # No running jobs found - cluster may be in pending or terminated state
        return common.ClusterInfo(
            instances={},
            head_instance_id=None,
            provider_name='slurm',
            provider_config=provider_config,
        )

    if len(running_jobs) > 1:
        # A relaunch of the same cluster name can momentarily leave more than
        # one running job for the deterministic cluster_name_on_cloud (e.g. an
        # old job has not fully exited when a new sbatch starts running). A
        # status query must not crash here, so warn and pick the newest job.
        # Slurm job IDs are monotonically increasing, so the largest numeric
        # ID is the most recent submission.
        def _job_id_sort_key(job: str) -> int:
            try:
                # Handle array/het job IDs like "123_4" or "123+0" by sorting
                # on the leading numeric component.
                return int(job.split('_')[0].split('+')[0])
            except ValueError:
                return -1

        running_jobs = sorted(running_jobs, key=_job_id_sort_key, reverse=True)
        logger.warning(
            f'Multiple running jobs found for cluster {cluster_name_on_cloud}: '
            f'{running_jobs}. Using the newest one ({running_jobs[0]}).')

    job_id = running_jobs[0]
    # Running jobs should already have nodes allocated
    nodes, node_ips = client.get_job_nodes(job_id)

    # Expose the per-cluster runtime dir so the backend can build paths
    # (e.g. for sky_app/sky_job_*) that resolve identically on the host
    # and inside the podman-hpc container, where HOME differs but the
    # runtime dir is bind-mounted at the same absolute path in both.
    tmpdir = skypilot_config.get_effective_region_config(cloud='slurm',
                                                         region=region,
                                                         keys=('tmpdir',),
                                                         default_value=None)
    provider_config['skypilot_runtime_dir'] = _skypilot_runtime_dir(
        tmpdir, cluster_name_on_cloud)

    instances = {
        f'{slurm_utils.instance_id(job_id, node)}': [
            common.InstanceInfo(
                instance_id=slurm_utils.instance_id(job_id, node),
                internal_ip=node_ip,
                external_ip=ssh_host,
                ssh_port=ssh_port,
                tags={
                    constants.TAG_SKYPILOT_CLUSTER_NAME: cluster_name_on_cloud,
                    'job_id': job_id,
                    'node': node,
                },
                node_name=slurm_utils.instance_id(job_id, node),
            )
        ] for node, node_ip in zip(nodes, node_ips)
    }

    return common.ClusterInfo(
        instances=instances,
        head_instance_id=slurm_utils.instance_id(job_id, nodes[0]),
        provider_name='slurm',
        provider_config=provider_config,
    )


def stop_instances(
    cluster_name_on_cloud: str,
    provider_config: Optional[Dict[str, Any]] = None,
    worker_only: bool = False,
) -> None:
    """Keep the Slurm virtual instances running."""
    raise NotImplementedError()


def terminate_instances(
    cluster_name_on_cloud: str,
    provider_config: Optional[Dict[str, Any]] = None,
    worker_only: bool = False,
) -> None:
    """See sky/provision/__init__.py"""
    assert provider_config is not None, cluster_name_on_cloud

    if worker_only:
        logger.warning(
            'worker_only=True is not supported for Slurm, this is a no-op.')
        return

    # Check if we are running inside a Slurm cluster (only happens with
    # autodown, where the Skylet invokes terminate_instances on the remote
    # cluster). In this case, use local execution instead of SSH.
    # This assumes that the compute node is able to run scancel.
    # TODO(kevin): Validate this assumption.
    if slurm_utils.is_inside_slurm_cluster():
        logger.debug('Running inside a Slurm cluster, using local execution')
        client = slurm.SlurmClient(is_inside_slurm_cluster=True)
    else:
        ssh_config_dict = provider_config['ssh']
        ssh_host = ssh_config_dict['hostname']
        ssh_port = int(ssh_config_dict['port'])
        ssh_user = ssh_config_dict.get('user')
        ssh_private_key = ssh_config_dict.get('private_key', None)
        ssh_proxy_command = ssh_config_dict.get('proxycommand', None)
        ssh_proxy_jump = ssh_config_dict.get('proxyjump', None)
        identities_only = ssh_config_dict.get('identities_only', False)
        ssh_certificate_file = ssh_config_dict.get('certificate_file', None)

        client = slurm.SlurmClient(
            ssh_host,
            ssh_port,
            ssh_user,
            ssh_private_key,
            ssh_proxy_command=ssh_proxy_command,
            ssh_proxy_jump=ssh_proxy_jump,
            identities_only=identities_only,
            ssh_certificate_file=ssh_certificate_file,
        )
    tracker = client.job_tracker(cluster_name_on_cloud)
    tracker.poll()
    # The job cache is populated from `squeue --states all`, which retains
    # terminal jobs (COMPLETED/FAILED/CANCELLED/...) for up to MinJobAge
    # (~300s). A relaunch of the same cluster name can therefore leave a
    # lingering terminal job alongside a fresh active one, so we must not
    # assume a single cached job here. Filter to active (non-terminal,
    # non-completing) jobs to decide whether scancel is needed.
    job_ids = tracker.jobs()
    if not job_ids:
        logger.debug(f'Job for cluster {cluster_name_on_cloud} not found, '
                     'it may have been terminated.')
        return

    # Terminal states where scancel is not needed or will fail.
    terminal_states = {
        'COMPLETED', 'CANCELLED', 'FAILED', 'TIMEOUT', 'NODE_FAIL', 'PREEMPTED',
        'SPECIAL_EXIT'
    }
    active_jobs = [
        j for j in job_ids
        if (tracker.job_info(j) or _EMPTY_JOB_INFO).state not in terminal_states
    ]
    if not active_jobs:
        logger.debug(
            f'All jobs for cluster {cluster_name_on_cloud} are already in a '
            'terminal state. No action needed.')
        return

    completing_jobs = [
        j for j in active_jobs
        if (tracker.job_info(j) or _EMPTY_JOB_INFO).state == 'COMPLETING'
    ]
    if len(completing_jobs) == len(active_jobs):
        # All active jobs are already being terminated. No action needed.
        logger.debug(
            f'Job for cluster {cluster_name_on_cloud} is already completing. '
            'No action needed.')
    else:
        # Plain scancel (no --signal) tells Slurm to actually cancel the job:
        # it sends SIGTERM, waits the configured KillWait grace period, then
        # SIGKILL. Note: scancel --signal TERM only delivers the signal
        # without cancelling the job — the job stays RUNNING if processes
        # survive SIGTERM.
        client.cancel_jobs_by_name(cluster_name_on_cloud)

    # Invalidate cached SSH-derived values for this cluster.
    invalidate_command_runner_cache(cluster_name_on_cloud)


def open_ports(
    cluster_name_on_cloud: str,
    ports: List[str],
    provider_config: Optional[Dict[str, Any]] = None,
) -> None:
    """See sky/provision/__init__.py"""
    del cluster_name_on_cloud, ports, provider_config
    pass


def cleanup_ports(
    cluster_name_on_cloud: str,
    ports: List[str],
    provider_config: Optional[Dict[str, Any]] = None,
) -> None:
    """See sky/provision/__init__.py"""
    del cluster_name_on_cloud, ports, provider_config
    pass


def _build_pyxis_args(cluster_name_on_cloud: str) -> str:
    """Build pyxis/enroot container args for srun.

    Uses :exec flag to attach to the already-running container (started with
    sleep infinity in sbatch). Container settings like --container-remap-root,
    --container-writable are preserved from when the container was created.
    """
    container_name = slurm_utils.pyxis_container_name(cluster_name_on_cloud)
    quoted_name = shlex.quote(container_name)
    return f'--container-remap-root --container-name={quoted_name}:exec'


def _build_podman_hpc_args(cluster_name_on_cloud: str,
                           remote_home_dir: str) -> str:
    """Build podman-hpc exec args for srun.

    Uses 'podman-hpc exec' to run commands inside the persistent
    container started during provisioning (with sleep infinity).
    This mirrors Pyxis's :exec pattern.
    """
    container_name = slurm_utils.podman_hpc_container_name(
        cluster_name_on_cloud)
    return (f'podman-hpc exec -i '
            f'--env TMPDIR=/tmp '
            f'--env SKYPILOT_NFS_HOME={remote_home_dir} '
            f'{shlex.quote(container_name)}')


# Cache for SSH-derived values in get_command_runners(). These values
# (remote_home_dir, workdir, tmpdir, has_container) are static for the
# lifetime of a cluster, so we cache them to avoid SSH round-trips on
# every call.
# Keyed by (slurm_cluster_name, cluster_name_on_cloud) so that a single
# sky launch failing over between Slurm clusters (e.g. cluster-a → cluster-b) does
# not reuse the previous cluster's remote_home_dir / workdir / tmpdir.
_command_runner_cache: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
_command_runner_cache_lock = threading.Lock()


def invalidate_command_runner_cache(cluster_name_on_cloud: str) -> None:
    """Invalidate the cached SSH-derived values for a cluster.

    Call this when a cluster is torn down or reprovisioned.
    """
    with _command_runner_cache_lock:
        for key in list(_command_runner_cache.keys()):
            if key[1] == cluster_name_on_cloud:
                _command_runner_cache.pop(key, None)


def get_command_runners(
    cluster_info: common.ClusterInfo,
    **credentials: Dict[str, Any],
) -> List[command_runner.SlurmCommandRunner]:
    """Get a command runner for the given cluster."""
    # For Slurm, we use the login node credentials from provider_config['ssh']
    # instead of `credentials` which is for ssh'ing to the SkyPilot cluster.
    del credentials
    assert cluster_info.provider_config is not None, cluster_info

    if cluster_info.head_instance_id is None:
        # No running job found
        return []

    head_instance = cluster_info.get_head_instance()
    assert head_instance is not None, 'Head instance not found'
    cluster_name_on_cloud = head_instance.tags.get(
        constants.TAG_SKYPILOT_CLUSTER_NAME, None)
    assert cluster_name_on_cloud is not None, cluster_info

    # There can only be one InstanceInfo per instance_id.
    instances = [
        instance_infos[0] for instance_infos in cluster_info.instances.values()
    ]

    provider_config = cluster_info.provider_config

    # Get login node SSH credentials.
    login_node_ssh_config = provider_config['ssh']
    login_node_ssh_hostname = login_node_ssh_config['hostname']
    login_node_ssh_port = int(login_node_ssh_config.get('port', 22))
    login_node_ssh_user = login_node_ssh_config.get('user')
    login_node_ssh_private_key = login_node_ssh_config.get('private_key', None)
    login_node_ssh_proxy_command = login_node_ssh_config.get(
        'proxycommand', None)
    login_node_ssh_proxy_jump = login_node_ssh_config.get('proxyjump', None)
    login_node_identities_only = login_node_ssh_config.get(
        'identities_only', False)
    login_node_ssh_certificate_file = login_node_ssh_config.get(
        'certificate_file', None)
    # For Slurm, multiple SkyPilot clusters may share the same underlying
    # Slurm login node. By using a fixed ssh_control_name ('__default__'),
    # we ensure that all connections to the same login node reuse the same
    # SSH ControlMaster process, avoiding repeated SSH handshakes.
    #
    # The %C token in ControlPath (see ssh_options_list) ensures that
    # connections to different login nodes use different sockets, avoiding
    # collisions between different Slurm clusters.
    ssh_control_name = command_runner.DEFAULT_SSH_CONTROL_NAME

    # Use cached SSH-derived values if available. These values (home dir,
    # env vars, container marker) are static for the lifetime of a cluster.
    cache_key = (provider_config.get('cluster'), cluster_name_on_cloud)
    with _command_runner_cache_lock:
        cached = _command_runner_cache.get(cache_key)

    if cached is not None:
        remote_home_dir = cached['remote_home_dir']
        workdir = cached['workdir']
        tmpdir = cached['tmpdir']
        has_container = cached['has_container']
    else:
        client = slurm.SlurmClient(
            login_node_ssh_hostname,
            login_node_ssh_port,
            login_node_ssh_user,
            login_node_ssh_private_key,
            ssh_proxy_command=login_node_ssh_proxy_command,
            ssh_proxy_jump=login_node_ssh_proxy_jump,
            identities_only=login_node_identities_only,
            ssh_certificate_file=login_node_ssh_certificate_file,
        )
        remote_home_dir = client.get_remote_home_dir()

        slurm_cluster_name = provider_config.get('cluster')
        workdir = skypilot_config.get_effective_region_config(
            cloud='slurm',
            region=slurm_cluster_name,
            keys=('workdir',),
            default_value=None)
        tmpdir = skypilot_config.get_effective_region_config(
            cloud='slurm',
            region=slurm_cluster_name,
            keys=('tmpdir',),
            default_value=None)
        if workdir is not None or tmpdir is not None:
            remote_env = client.get_env()
            if workdir is not None:
                workdir = slurm_utils.expand_path_vars(workdir, remote_env)
            if tmpdir is not None:
                tmpdir = slurm_utils.expand_path_vars(tmpdir, remote_env)

        sky_base_dir = workdir if workdir is not None else remote_home_dir
        assert os.path.isabs(sky_base_dir), (
            f'sky_base_dir must be absolute, got: {sky_base_dir}')
        sky_cluster_home_dir = _sky_cluster_home_dir(sky_base_dir,
                                                     cluster_name_on_cloud)
        container_marker = (f'{sky_cluster_home_dir}/'
                            f'{slurm_utils.SLURM_CONTAINER_MARKER_FILE}')
        has_container = client.check_file_exists(container_marker)

        with _command_runner_cache_lock:
            _command_runner_cache[cache_key] = {
                'remote_home_dir': remote_home_dir,
                'workdir': workdir,
                'tmpdir': tmpdir,
                'has_container': has_container,
            }

    sky_base_dir = workdir if workdir is not None else remote_home_dir
    assert os.path.isabs(sky_base_dir), (
        f'sky_base_dir must be absolute, got: {sky_base_dir}')
    sky_cluster_home_dir = _sky_cluster_home_dir(sky_base_dir,
                                                 cluster_name_on_cloud)
    container_runtime = provider_config.get('container_runtime', None)
    container_args = None
    if has_container:
        if container_runtime == 'podman-hpc':
            container_args = _build_podman_hpc_args(cluster_name_on_cloud,
                                                    remote_home_dir)
        else:
            container_args = _build_pyxis_args(cluster_name_on_cloud)

    runners = [
        # Note: For Slurm, the external IP for all instances is the same,
        # it is the login node's. The internal IP is the private IP of the node.
        command_runner.SlurmCommandRunner(
            (instance_info.external_ip or '', instance_info.ssh_port),
            login_node_ssh_user,
            login_node_ssh_private_key,
            sky_dir=sky_cluster_home_dir,
            skypilot_runtime_dir=_skypilot_runtime_dir(tmpdir,
                                                       cluster_name_on_cloud),
            job_id=instance_info.tags['job_id'],
            slurm_node=instance_info.tags['node'],
            ssh_proxy_jump=login_node_ssh_proxy_jump,
            ssh_proxy_command=login_node_ssh_proxy_command,
            ssh_control_name=ssh_control_name,
            force_control_master=True,
            container_args=container_args,
            enable_interactive_auth=True,
            # Allow ssh-agent and default key fallback for Slurm.
            disable_identities_only=True,
            ssh_certificate_file=login_node_ssh_certificate_file,
        ) for instance_info in instances
    ]

    return runners
