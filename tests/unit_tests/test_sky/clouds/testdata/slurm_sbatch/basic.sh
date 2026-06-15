#!/bin/bash
#SBATCH --job-name=test-cluster-no-container
#SBATCH --output=/home/testuser/.sky_provision/slurm-%j.out
#SBATCH --error=/home/testuser/.sky_provision/slurm-%j.out
#SBATCH --nodes=1
#SBATCH --time=7-00:00:00
#SBATCH --wait-all-nodes=1
# Let the job be terminated rather than requeued implicitly.
#SBATCH --no-requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=8192M


# Cleanup function to remove cluster dirs on job termination.
cleanup() {
    saved_exit=$?
    # The Skylet is daemonized, so it is not automatically terminated when
    # the Slurm job is terminated, we need to kill it manually.
    echo "Terminating Skylet..."
    if [ -f "/tmp/test-cluster-no-container/.sky/skylet_pid" ]; then
        kill $(cat "/tmp/test-cluster-no-container/.sky/skylet_pid") 2>/dev/null || true
    fi
    echo "Cleaning up sky directories..."
    # Remove the per-node enroot container, if it exists.
    # This is only needed when container_scope=global.
    # When container_scope=job, named containers are removed automatically
    # at the end of the Slurm job, see: https://github.com/NVIDIA/pyxis/wiki/Setup#slurm-epilog
    srun --nodes=1 --ntasks-per-node=1 enroot remove -f pyxis_test-cluster-no-container 2>/dev/null || true
    # Remove podman-hpc container, if it exists.
    srun --nodes=1 --ntasks-per-node=1 podman-hpc rm -f sky-test-cluster-no-container 2>/dev/null || true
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
    srun --nodes=1 bash -c '        if command -v podman-hpc >/dev/null 2>&1; then             podman-hpc unshare rm -rf /tmp/test-cluster-no-container 2>/dev/null ||                 rm -rf /tmp/test-cluster-no-container 2>/dev/null || true;         else             rm -rf /tmp/test-cluster-no-container 2>/dev/null || true;         fi'
    rm -rf /home/testuser/.sky_clusters/test-cluster-no-container
    exit $saved_exit
}
# Run cleanup on any exit, including container init failures.
trap cleanup EXIT
# On SIGTERM (job cancellation via scancel), exit 0 so cleanup treats
# it as a graceful shutdown rather than propagating an error code.
trap 'exit 0' TERM

# Create sky home directory and subdirectories for the cluster.
mkdir -p /home/testuser/.sky_clusters/test-cluster-no-container/sky_logs /home/testuser/.sky_clusters/test-cluster-no-container/sky_workdir /home/testuser/.sky_clusters/test-cluster-no-container/sky_templates /home/testuser/.sky_clusters/test-cluster-no-container/.sky
# Remove stale ready signal from a previous job on the same cluster name.
# Without this, _wait_for_job_ready finds the old file and returns before
# the container is actually initialized.
rm -f /home/testuser/.sky_clusters/test-cluster-no-container/.sky_sbatch_ready
# Clean any leftover runtime dir from a previous job on the same node
# (e.g. a zombie job whose cleanup trap never ran), then recreate it.
# This prevents stale miniconda/venv dirs from breaking setup.
# Files created inside a rootless podman container are owned by a host
# subuid the user can't rm directly, so we use `podman-hpc unshare`
# (which maps the user back to uid 0 within their subuid range) and
# fall back to plain rm for non-podman-hpc paths.
srun --nodes=1 bash -c '    if command -v podman-hpc >/dev/null 2>&1; then         podman-hpc unshare rm -rf /tmp/test-cluster-no-container 2>/dev/null ||             rm -rf /tmp/test-cluster-no-container 2>/dev/null || true;     else         rm -rf /tmp/test-cluster-no-container 2>/dev/null || true;     fi'
# Create sky runtime directory on each node, including .sky/sky_app
# which is needed under the runtime dir for podman-hpc (where the
# runtime dir is mounted as /root inside the container).
srun --nodes=1 mkdir -p /tmp/test-cluster-no-container/.sky/sky_app
# Set up authorized_keys for SSH proxy (Dropbear) authentication.

# Marker file to indicate we're in a Slurm cluster.
touch /home/testuser/.sky_clusters/test-cluster-no-container/.sky_slurm_cluster
# Store proctrack type for task executor to read.
echo 'cgroup' > /home/testuser/.sky_clusters/test-cluster-no-container/.sky_proctrack_type
# Suppress login messages.
touch /home/testuser/.sky_clusters/test-cluster-no-container/.hushlogin

touch /home/testuser/.sky_clusters/test-cluster-no-container/.sky_sbatch_ready
sleep infinity
