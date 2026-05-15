"""Tests for RunPod real-time availability filtering and its fallback.

The realtime filter calls RunPod's public GraphQL API. The field we depend on
(`gpuTypes.lowestPrice.gpuTypeDatacenters`) is not in RunPod's published schema
reference, so we must degrade gracefully if it ever disappears or the endpoint
becomes unreachable. These tests pin that fallback behavior.
"""
import unittest.mock as mock

import pytest

from sky import clouds
from sky.clouds import runpod as runpod_cloud
from sky.provision.runpod import utils as runpod_utils


@pytest.fixture(autouse=True)
def _clear_availability_cache():
    """Reset the module-level TTL cache between tests."""
    runpod_utils._availability_cache.clear()
    yield
    runpod_utils._availability_cache.clear()


class TestAvailabilityQuery:
    """Tests for `query_available_zones_for_instance` directly."""

    def test_cpu_instance_skips_query(self):
        # CPU instance types don't go through realtime availability at all.
        assert runpod_utils.query_available_zones_for_instance(
            'cpu3c-2-4') is None

    @mock.patch.object(runpod_utils, 'runpod')
    def test_success_returns_all_listed_dcs(self, mock_runpod):
        # RunPod's contract: a DC's presence in gpuTypeDatacenters means it has
        # capacity for the (gpuCount, secureCloud) filter we sent. The per-entry
        # `availability` field is ignored — we trust the upstream filter and
        # include any listed DC, even ones with a non-'AVAILABLE' value, so we
        # never miss a DC that could in principle launch.
        mock_runpod.runpod.api.graphql.run_graphql_query.return_value = {
            'data': {
                'gpuTypes': [{
                    'lowestPrice': {
                        'gpuTypeDatacenters': [
                            {
                                'dataCenterId': 'US-NC-1',
                                'availability': 'AVAILABLE'
                            },
                            {
                                'dataCenterId': 'EUR-IS-1',
                                'availability': 'AVAILABLE'
                            },
                            # Non-'AVAILABLE' enum value: still kept.
                            {
                                'dataCenterId': 'US-CA-1',
                                'availability': 'LOW'
                            },
                        ]
                    }
                }]
            }
        }
        result = runpod_utils.query_available_zones_for_instance(
            '1x_RTX5090_SECURE')
        assert result == frozenset({'US-NC-1', 'EUR-IS-1', 'US-CA-1'})

    @mock.patch.object(runpod_utils, 'runpod')
    def test_empty_result_when_no_dcs_available(self, mock_runpod):
        mock_runpod.runpod.api.graphql.run_graphql_query.return_value = {
            'data': {
                'gpuTypes': [{
                    'lowestPrice': {
                        'gpuTypeDatacenters': []
                    }
                }]
            }
        }
        result = runpod_utils.query_available_zones_for_instance(
            '1x_RTX5090_SECURE')
        # Empty frozenset is meaningful — it means "queried, nothing available."
        assert result == frozenset()
        assert result is not None

    @mock.patch.object(runpod_utils, 'logger')
    @mock.patch.object(runpod_utils, 'runpod')
    def test_graphql_exception_returns_none_and_warns(self, mock_runpod,
                                                      mock_logger):
        """GraphQL failure → return None (signals 'unknown'), log a warning."""
        mock_runpod.runpod.api.graphql.run_graphql_query.side_effect = (
            RuntimeError('GraphQL endpoint unreachable'))

        result = runpod_utils.query_available_zones_for_instance(
            '1x_RTX5090_SECURE')

        assert result is None
        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        assert 'falling back to catalog' in warning_msg

    @mock.patch.object(runpod_utils, 'runpod')
    def test_unknown_gpu_returns_none(self, mock_runpod):
        # GPU not in GPU_NAME_MAP → KeyError → caught → None.
        # The GraphQL endpoint must not be reached in this case.
        result = runpod_utils.query_available_zones_for_instance(
            '1x_NONEXISTENTGPU_SECURE')
        assert result is None
        mock_runpod.runpod.api.graphql.run_graphql_query.assert_not_called()

    @mock.patch.object(runpod_utils, 'runpod')
    def test_repeated_lookups_use_cache(self, mock_runpod):
        mock_runpod.runpod.api.graphql.run_graphql_query.return_value = {
            'data': {
                'gpuTypes': [{
                    'lowestPrice': {
                        'gpuTypeDatacenters': [{
                            'dataCenterId': 'US-NC-1',
                            'availability': 'AVAILABLE'
                        }]
                    }
                }]
            }
        }
        first = runpod_utils.query_available_zones_for_instance(
            '1x_RTX5090_SECURE')
        second = runpod_utils.query_available_zones_for_instance(
            '1x_RTX5090_SECURE')
        assert first == second == frozenset({'US-NC-1'})
        # Only one GraphQL call despite two lookups.
        assert (
            mock_runpod.runpod.api.graphql.run_graphql_query.call_count == 1)


class TestRegionsWithOfferingFallback:
    """End-to-end: regions_with_offering behavior when realtime fails."""

    def _fake_catalog_regions(self):
        # A minimal stand-in for catalog.get_region_zones_for_instance_type.
        us = clouds.Region('US').set_zones(
            [clouds.Zone(name='US-NC-1'),
             clouds.Zone(name='US-CA-1')])
        ca = clouds.Region('CA').set_zones([clouds.Zone(name='CA-MTL-1')])
        return [us, ca]

    @mock.patch.object(runpod_cloud, 'catalog')
    @mock.patch.object(runpod_utils, 'runpod')
    def test_graphql_failure_preserves_full_catalog(self, mock_runpod,
                                                    mock_catalog):
        """When the GraphQL call raises, regions_with_offering must return the
        unfiltered catalog — we're back to pre-PR behavior, not blocking."""
        mock_runpod.runpod.api.graphql.run_graphql_query.side_effect = (
            RuntimeError('GraphQL is down'))
        mock_catalog.get_region_zones_for_instance_type.return_value = (
            self._fake_catalog_regions())

        regions = runpod_cloud.RunPod.regions_with_offering(
            instance_type='1x_RTX5090_SECURE',
            accelerators=None,
            use_spot=False,
            region=None,
            zone=None,
        )

        # Same two regions and zones as the catalog returned, untouched.
        names = {(r.name, tuple(z.name for z in r.zones)) for r in regions}
        assert names == {
            ('US', ('US-NC-1', 'US-CA-1')),
            ('CA', ('CA-MTL-1',)),
        }

    @mock.patch.object(runpod_cloud, 'catalog')
    @mock.patch.object(runpod_utils, 'runpod')
    def test_realtime_intersects_with_catalog(self, mock_runpod, mock_catalog):
        mock_catalog.get_region_zones_for_instance_type.return_value = (
            self._fake_catalog_regions())
        mock_runpod.runpod.api.graphql.run_graphql_query.return_value = {
            'data': {
                'gpuTypes': [{
                    'lowestPrice': {
                        'gpuTypeDatacenters': [{
                            'dataCenterId': 'US-NC-1',
                            'availability': 'AVAILABLE'
                        }]
                    }
                }]
            }
        }

        regions = runpod_cloud.RunPod.regions_with_offering(
            instance_type='1x_RTX5090_SECURE',
            accelerators=None,
            use_spot=False,
            region=None,
            zone=None,
        )

        # Only US remains (CA has no realtime availability), and only US-NC-1
        # within US (US-CA-1 isn't in the available set).
        assert [r.name for r in regions] == ['US']
        assert [z.name for z in regions[0].zones] == ['US-NC-1']

    @mock.patch.object(runpod_cloud, 'catalog')
    @mock.patch.object(runpod_utils, 'runpod')
    def test_realtime_empty_returns_no_regions(self, mock_runpod, mock_catalog):
        """When realtime says nothing is available anywhere, return [] — the
        optimizer should fail over to another cloud, not silently launch into
        the catalog's stale view."""
        mock_catalog.get_region_zones_for_instance_type.return_value = (
            self._fake_catalog_regions())
        mock_runpod.runpod.api.graphql.run_graphql_query.return_value = {
            'data': {
                'gpuTypes': [{
                    'lowestPrice': {
                        'gpuTypeDatacenters': []
                    }
                }]
            }
        }

        regions = runpod_cloud.RunPod.regions_with_offering(
            instance_type='1x_RTX5090_SECURE',
            accelerators=None,
            use_spot=False,
            region=None,
            zone=None,
        )
        assert regions == []
