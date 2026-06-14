"""Regression tests for the Vast search+buy critical section lock.

The Vast buy-race fix serializes ``search_offers`` + ``create_instance``
behind a cross-process lock so concurrent pool workers cannot purchase the
same offer before it disappears from search results. The M6 review fix
additionally moved ``time.sleep(post_launch_delay)`` OUTSIDE the lock so the
per-worker delay does not needlessly serialize.

These tests assert that invariant directly by recording a timeline of when
the lock is acquired/released relative to the Vast SDK calls and the sleep.
They are written to FAIL if someone:
  * moves ``search_offers`` or ``create_instance`` outside the lock, or
  * moves ``time.sleep`` back inside the lock.
"""
from unittest import mock

import pytest

from sky.provision.vast import utils as vast_utils


class _RecordingLock:
    """A fake lock that appends acquire/release markers to a shared timeline.

    It mimics the context-manager protocol used by ``with _launch_lock:`` so
    we can observe exactly when the critical section is entered and exited
    relative to the recorded Vast SDK calls.
    """

    def __init__(self, timeline):
        self._timeline = timeline
        self.held = False

    def __enter__(self):
        self.held = True
        self._timeline.append('acquire')
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.held = False
        self._timeline.append('release')
        return False


def _build_vast_sdk_mock(timeline, lock):
    """Builds a fake vast SDK whose calls record into ``timeline``.

    Each recorded entry also captures whether the lock was held at call time,
    so a single assertion can verify both ordering and mutual-exclusion.
    """
    sdk = mock.MagicMock()

    def _record(name, retval):

        def _fn(*args, **kwargs):
            del args, kwargs
            timeline.append((name, lock.held))
            return retval

        return _fn

    sdk.api_key = 'fake-api-key'
    sdk.search_offers.side_effect = _record('search_offers', [{
        'id': 42,
        'min_bid': 0.1,
    }])
    sdk.create_instance.side_effect = _record('create_instance',
                                              {'new_contract': 999})
    sdk.show_instance.side_effect = _record('show_instance', {'id': '999'})
    return sdk


@pytest.fixture
def patched_vast(monkeypatch):
    """Patches the lock, the vast() accessor, and time.sleep on a timeline."""
    timeline = []
    lock = _RecordingLock(timeline)
    monkeypatch.setattr(vast_utils, '_launch_lock', lock)

    sdk = _build_vast_sdk_mock(timeline, lock)
    # vast_utils calls ``vast.vast()`` for every SDK operation; route them all
    # to our recording SDK.
    monkeypatch.setattr(vast_utils.vast, 'vast', lambda: sdk)

    def _record_sleep(_seconds):
        timeline.append(('sleep', lock.held))

    monkeypatch.setattr(vast_utils.time, 'sleep', _record_sleep)

    return timeline, lock, sdk


def _launch(**overrides):
    kwargs = dict(
        name='test-cluster-head',
        instance_type='1x-RTX_4090-16384',
        region='somewhere-US',
        disk_size=50,
        image_name='my/image:tag',
        ports=None,
        preemptible=False,
        secure_only=False,
        post_launch_delay=7,
    )
    kwargs.update(overrides)
    return vast_utils.launch(**kwargs)


def test_search_and_buy_run_inside_lock(patched_vast):
    """search_offers and create_instance must execute while the lock is held."""
    timeline, _lock, sdk = patched_vast

    result = _launch()
    assert result == '999'

    # Map SDK-call name -> whether the lock was held when it was invoked.
    # acquire/release markers are bare strings; SDK calls are (name, held).
    held_at = {
        entry[0]: entry[1] for entry in timeline if isinstance(entry, tuple)
    }
    assert held_at['search_offers'] is True, (
        'search_offers must run inside the launch lock (buy-race fix)')
    assert held_at['create_instance'] is True, (
        'create_instance must run inside the launch lock (buy-race fix)')


def test_sleep_runs_outside_lock(patched_vast):
    """post_launch_delay sleep must NOT be held while the lock is held (M6)."""
    timeline, _lock, _sdk = patched_vast

    _launch()

    held_at = [
        entry[1]
        for entry in timeline
        if isinstance(entry, tuple) and entry[0] == 'sleep'
    ]
    assert held_at == [
        False
    ], ('time.sleep(post_launch_delay) must run OUTSIDE the launch lock so '
        'the per-worker delay does not serialize all workers (M6 fix)')


def test_critical_section_ordering(patched_vast):
    """Full timeline: acquire, search, buy, release, then sleep."""
    timeline, _lock, _sdk = patched_vast

    _launch()

    # Collapse the timeline to an ordered list of event names.
    names = [
        entry if isinstance(entry, str) else entry[0] for entry in timeline
    ]

    acquire_idx = names.index('acquire')
    release_idx = names.index('release')
    search_idx = names.index('search_offers')
    create_idx = names.index('create_instance')
    sleep_idx = names.index('sleep')

    # search + buy strictly between acquire and release.
    assert acquire_idx < search_idx < release_idx
    assert acquire_idx < create_idx < release_idx
    # search precedes buy (we must find the offer before purchasing it).
    assert search_idx < create_idx
    # The delay happens AFTER the lock is released, but still after the buy.
    assert release_idx < sleep_idx
    assert create_idx < sleep_idx


def test_lock_acquired_with_bounded_timeout():
    """The module-level lock must carry a bounded acquisition timeout (M6).

    Without a timeout a hung holder would wedge every Vast launch forever.
    """
    assert vast_utils._LAUNCH_LOCK_TIMEOUT_SECONDS is not None
    assert vast_utils._LAUNCH_LOCK_TIMEOUT_SECONDS > 0
    # The real lock object must have been constructed with that timeout.
    assert vast_utils._launch_lock.timeout == (
        vast_utils._LAUNCH_LOCK_TIMEOUT_SECONDS)
