/**
 * Tests for getPoolStatus in @/data/connectors/jobs.
 *
 * The managed-jobs fetch (used only to decorate pools with job counts) must
 * run concurrently with the pool-status request chain, not after it: each
 * costs >1s of server time, so serializing them doubles pool page latency.
 */

jest.mock('@/data/connectors/client', () => ({
  apiClient: {
    post: jest.fn(),
    get: jest.fn(),
    fetch: jest.fn(),
  },
}));
jest.mock('@/lib/cache', () => ({
  __esModule: true,
  default: { get: jest.fn(), invalidate: jest.fn() },
}));
jest.mock('@/data/connectors/toast', () => ({ showToast: jest.fn() }));
jest.mock('@/lib/jobs-cache-manager', () => ({
  __esModule: true,
  default: {},
}));
jest.mock('@/lib/analytics', () => ({ trackJobAction: jest.fn() }));
jest.mock('@/plugins/dataEnhancement', () => ({
  applyEnhancements: jest.fn((type, data) => data),
}));

import { apiClient } from '@/data/connectors/client';
import dashboardCache from '@/lib/cache';
import { getPoolStatus } from '@/data/connectors/jobs';

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const flushMicrotasks = () => new Promise((res) => setTimeout(res, 0));

function mockPoolStatusChain(poolStatusResult) {
  apiClient.post.mockResolvedValue({
    ok: true,
    headers: { get: () => 'req-id-1' },
  });
  apiClient.get.mockReturnValue(poolStatusResult.promise);
}

function poolStatusResponse(pools) {
  return {
    ok: true,
    status: 200,
    json: async () => ({ return_value: JSON.stringify(pools) }),
  };
}

describe('getPoolStatus', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('fetches managed jobs concurrently with the pool status chain', async () => {
    const poolStatusResult = deferred();
    mockPoolStatusChain(poolStatusResult);
    const jobsResult = deferred();
    dashboardCache.get.mockReturnValue(jobsResult.promise);

    const resultPromise = getPoolStatus();
    await flushMicrotasks();

    // The jobs fetch must have started while the pool status request is
    // still in flight (poolStatusResult is unresolved here).
    expect(dashboardCache.get).toHaveBeenCalledTimes(1);

    poolStatusResult.resolve(poolStatusResponse([{ name: 'p1' }]));
    jobsResult.resolve({
      jobs: [
        { pool: 'p1', status: 'RUNNING' },
        { pool: 'p1', status: 'SUCCEEDED' }, // terminal: excluded from counts
      ],
      controllerStopped: false,
    });

    const result = await resultPromise;
    expect(result.controllerStopped).toBe(false);
    expect(result.pools).toEqual([{ name: 'p1', jobCounts: { RUNNING: 1 } }]);
  });

  test('returns pools with empty job counts when the jobs fetch fails', async () => {
    const poolStatusResult = deferred();
    mockPoolStatusChain(poolStatusResult);
    dashboardCache.get.mockReturnValue(Promise.reject(new Error('boom')));

    const resultPromise = getPoolStatus();
    poolStatusResult.resolve(poolStatusResponse([{ name: 'p1' }]));

    const result = await resultPromise;
    expect(result.pools).toEqual([{ name: 'p1', jobCounts: {} }]);
    expect(result.controllerStopped).toBe(false);
  });
});
