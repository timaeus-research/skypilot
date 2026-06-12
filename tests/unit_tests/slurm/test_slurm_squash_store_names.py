"""Regression tests: podman-hpc squash-store name collisions.

podman-hpc 1.1.0's drop_tag renames a replaced 'repo:tag' image name to
the bare 'repo' name instead of removing it. After the same tag is
replaced twice, two images hold the identical bare name and podman
refuses to load the read-only squash store entirely:
    Error: read-only image store assigns the same name to multiple images
Every podman command on every node then exits 125 until the store is
repaired. Fixed upstream in podman-hpc v1.1.1 (commit d6f9fd9).

The provisioner runs _FREE_SQUASH_STORE_NAMES_PY on the login node
before every pull to pre-apply the upstream fix's semantics: it edits
names in images.json (atomically) and never deletes images or squash
files, because squash files may be mounted by running clusters and
image generations can share them.

These tests execute the embedded script exactly as shipped, via
``python3 -c`` with the target image as argv[1]. They cover the
collision-prevention and self-heal semantics; they cannot prove the
script's Python 3.6 compatibility (login nodes run SLES python3.6),
which remains a review-time constraint.
"""
import json
import os
import subprocess
import sys

from sky.provision.slurm.instance import _FREE_SQUASH_STORE_NAMES_PY

GPU = 'ghcr.io/timaeus-research/timaeus/gpu-runner'


def run_script(tmp_path, target, store, env_overrides=None):
    """Run the shipped script against a store; return (proc, store_after)."""
    images_dir = tmp_path / 'overlay-images'
    images_dir.mkdir(parents=True, exist_ok=True)
    images_json = images_dir / 'images.json'
    if store is not None:
        images_json.write_text(json.dumps(store))
    env = {k: v for k, v in os.environ.items() if k != 'SQUASH_DIR'}
    env['SQUASH_DIR'] = str(tmp_path)
    if env_overrides:
        env.update(env_overrides)
        env = {k: v for k, v in env.items() if v is not None}
    proc = subprocess.run(
        [sys.executable, '-c', _FREE_SQUASH_STORE_NAMES_PY, target],
        env=env,
        capture_output=True,
        text=True,
        check=False)
    try:
        store_after = (json.loads(images_json.read_text())
                       if images_json.exists() else None)
    except ValueError:
        # The corrupt-store test leaves images.json unparseable.
        store_after = None
    return proc, store_after


def names_by_id(store):
    return {img['id']: sorted(img.get('names') or []) for img in store}


def test_poisoned_store_healed_without_removing_records(tmp_path):
    """The original outage shape: two bare-name holders + one ':latest'.

    Both bare names must be freed so podman can load the store again,
    and all three records must survive (their squash files may be
    mounted by running clusters).
    """
    store = [
        {
            'id': 'v1',
            'created': '2026-04-24T00:00:00Z',
            'names': [GPU]
        },
        {
            'id': 'v2',
            'created': '2026-05-20T00:00:00Z',
            'names': [GPU]
        },
        {
            'id': 'v3',
            'created': '2026-06-01T00:00:00Z',
            'names': [GPU + ':latest']
        },
    ]
    proc, after = run_script(tmp_path, GPU + ':latest', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {
        'v1': [],
        'v2': [],
        'v3': [GPU + ':latest'],
    }
    assert len(after) == 3


def test_unqualified_ref_matches_podman_name_normalization(tmp_path):
    """podman stores 'ubuntu:22.04' as 'docker.io/library/ubuntu:22.04',
    so the bare-name candidates must include the docker.io/library/
    prefix or prevention silently no-ops for unqualified references.
    """
    store = [
        {
            'id': 'u1',
            'created': '2026-01-01T00:00:00Z',
            'names': ['docker.io/library/ubuntu']
        },
        {
            'id': 'u2',
            'created': '2026-02-01T00:00:00Z',
            'names': ['docker.io/library/ubuntu:22.04']
        },
    ]
    proc, after = run_script(tmp_path, 'ubuntu:22.04', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {
        'u1': [],
        'u2': ['docker.io/library/ubuntu:22.04'],
    }


def test_target_image_keeps_its_tag_loses_only_bare_name(tmp_path):
    """An image holding both the bare name and the target tag (registry
    rollback re-pull) must keep the tag: only the bare name collides.
    """
    store = [{
        'id': 'x',
        'created': '2026-01-01T00:00:00Z',
        'names': [GPU, GPU + ':latest']
    }]
    proc, after = run_script(tmp_path, GPU + ':latest', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {'x': [GPU + ':latest']}


def test_repeated_name_on_single_image_is_not_a_conflict(tmp_path):
    """Duplicate-name detection must count distinct image IDs, not raw
    name occurrences; a single image listing a name twice must not be
    stripped of it.
    """
    store = [{
        'id': 's',
        'created': '2026-01-01T00:00:00Z',
        'names': ['r:t', 'r:t']
    }]
    proc, after = run_script(tmp_path, GPU + ':latest', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {'s': ['r:t', 'r:t']}


def test_duplicated_tag_on_unrelated_repo_keeps_newest(tmp_path):
    """Self-heal applies to any duplicated name, not just the target's:
    the newest claimant keeps the name, older claimants lose it.
    """
    store = [
        {
            'id': 'a',
            'created': '2026-01-01T00:00:00Z',
            'names': ['docker.io/library/ubuntu:rolling']
        },
        {
            'id': 'b',
            'created': '2026-03-01T00:00:00Z',
            'names': ['docker.io/library/ubuntu:rolling']
        },
    ]
    proc, after = run_script(tmp_path, GPU + ':latest', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {
        'a': [],
        'b': ['docker.io/library/ubuntu:rolling'],
    }


def test_pristine_store_is_not_rewritten(tmp_path):
    """A store with no collisions must not be rewritten at all (the
    rewrite is a read-modify-write against concurrent podman writers,
    so gratuitous writes widen the race window).
    """
    store = [{
        'id': 'v3',
        'created': '2026-06-01T00:00:00Z',
        'names': [GPU + ':latest']
    }]
    images_json = tmp_path / 'overlay-images' / 'images.json'
    proc, _ = run_script(tmp_path, GPU + ':latest', store)
    assert proc.returncode == 0, proc.stderr
    assert images_json.read_text() == json.dumps(store)


def test_digest_reference_is_a_noop(tmp_path):
    """Digest references never collide (drop_tag never fires for them),
    so prevention must leave the store alone.
    """
    store = [{'id': 'v1', 'created': '2026-01-01T00:00:00Z', 'names': [GPU]}]
    proc, after = run_script(tmp_path, GPU + '@sha256:abcd', store)
    assert proc.returncode == 0, proc.stderr
    assert names_by_id(after) == {'v1': [GPU]}


def test_unset_squash_dir_and_scratch_skips(tmp_path):
    """Without SQUASH_DIR or SCRATCH the script must skip rather than
    guess a world-writable /tmp path (another login-node user could
    pre-create it).
    """
    proc, _ = run_script(tmp_path,
                         GPU + ':latest',
                         None,
                         env_overrides={
                             'SQUASH_DIR': None,
                             'SCRATCH': None
                         })
    assert proc.returncode == 0, proc.stderr
    assert 'skipping' in proc.stdout


def test_missing_images_json_is_a_noop(tmp_path):
    proc, after = run_script(tmp_path, GPU + ':latest', None)
    assert proc.returncode == 0, proc.stderr
    assert after is None


def test_corrupt_images_json_fails_loudly_after_retries(tmp_path):
    """A truncated images.json (concurrent non-atomic podman-hpc write)
    is retried, then must fail the launch with a clear error rather
    than proceeding into a pull that would die cryptically later.
    """
    images_dir = tmp_path / 'overlay-images'
    images_dir.mkdir(parents=True)
    (images_dir / 'images.json').write_text('{"truncated": ')
    proc, _ = run_script(tmp_path, GPU + ':latest', None)
    assert proc.returncode != 0
    assert 'unreadable' in proc.stderr
