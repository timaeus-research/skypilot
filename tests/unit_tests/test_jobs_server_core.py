"""Tests for sky/jobs/server/core.py.

Focused on the consolidation-mode fast path in
``_DefaultManagedJobRunner.fetch_managed_job_table``: with a
``LocalResourcesHandle`` (consolidation mode), the job table must be read
from the local state DB in-process instead of spawning a ``python -c``
subprocess via run_on_head, which pays ~1s of ``import sky`` per call.
"""
# pylint: disable=protected-access
from unittest import mock

from sky import backends
from sky.jobs import utils as managed_job_utils
from sky.jobs.server import core


def _fetch_kwargs(handle, backend):
    return dict(
        handle=handle,
        backend=backend,
        skip_finished=True,
        accessible_workspaces=['default'],
        job_ids=None,
        workspace_match=None,
        name_match=None,
        pool_match=None,
        page=None,
        limit=None,
        user_hashes=None,
        statuses=None,
        fields=['pool', 'status'],
        sort_by=None,
        sort_order=None,
    )


_LOADED = ([{
    'job_id': 1
}], 1, managed_job_utils.ManagedJobQueueResultType.DICT, 1, {
    'RUNNING': 1
})


class TestFetchManagedJobTableConsolidationFastPath:
    """LocalResourcesHandle -> in-process dump; remote -> run_on_head."""

    def test_local_handle_skips_run_on_head(self):
        handle = mock.MagicMock(spec=backends.LocalResourcesHandle)
        backend = mock.MagicMock(spec=backends.CloudVmRayBackend)
        with mock.patch(
                'sky.jobs.server.core.managed_job_utils.'
                'dump_managed_job_queue',
                return_value='payload') as mock_dump, \
             mock.patch(
                 'sky.jobs.server.core.managed_job_utils.'
                 'load_managed_job_queue',
                 return_value=_LOADED) as mock_load:
            result = core._DefaultManagedJobRunner().fetch_managed_job_table(
                **_fetch_kwargs(handle, backend))
        mock_dump.assert_called_once_with(skip_finished=True,
                                          accessible_workspaces=['default'],
                                          job_ids=None,
                                          workspace_match=None,
                                          name_match=None,
                                          pool_match=None,
                                          page=None,
                                          limit=None,
                                          user_hashes=None,
                                          statuses=None,
                                          fields=['pool', 'status'],
                                          sort_by=None,
                                          sort_order=None)
        mock_load.assert_called_once_with('payload')
        backend.run_on_head.assert_not_called()
        assert result == _LOADED

    def test_remote_handle_still_uses_run_on_head(self):
        handle = mock.MagicMock(spec=backends.CloudVmRayResourceHandle)
        backend = mock.MagicMock(spec=backends.CloudVmRayBackend)
        backend.run_on_head.return_value = (0, 'payload', '')
        with mock.patch(
                'sky.jobs.server.core.managed_job_utils.'
                'dump_managed_job_queue') as mock_dump, \
             mock.patch(
                 'sky.jobs.server.core.managed_job_utils.'
                 'load_managed_job_queue',
                 return_value=_LOADED) as mock_load:
            result = core._DefaultManagedJobRunner().fetch_managed_job_table(
                **_fetch_kwargs(handle, backend))
        backend.run_on_head.assert_called_once()
        mock_dump.assert_not_called()
        mock_load.assert_called_once_with('payload')
        assert result == _LOADED
