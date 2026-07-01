/**
 * Tests for JobsCacheManager server-side pagination.
 *
 * Regression guard: the default (no-plugin) path must fetch only the requested
 * page from the server and must NEVER issue the old unbounded full-dataset
 * fetch (the source of the multi-hundred-MB queue_v2 blobs).
 */
import { JobsCacheManager } from './jobs-cache-manager';

const mockGetManagedJobs = jest.fn();

jest.mock('@/data/connectors/jobs', () => ({
  getManagedJobs: (...args) => mockGetManagedJobs(...args),
}));

// dashboardCache.get(fn, args) -> fn(...args), so we can inspect the fetch args.
jest.mock('./cache', () => ({
  __esModule: true,
  default: {
    get: (fn, args) => fn(...args),
  },
}));

describe('JobsCacheManager server-side pagination', () => {
  beforeEach(() => {
    mockGetManagedJobs.mockReset();
    mockGetManagedJobs.mockResolvedValue({
      jobs: [],
      total: 0,
      totalNoFilter: 0,
      statusCounts: {},
    });
    // Ensure the no-plugin (default) path is exercised.
    if (typeof window !== 'undefined') {
      delete window.__skyJobsPaginationFetch;
    }
  });

  test('fetches one bounded page with sort and never the full dataset', async () => {
    const mgr = new JobsCacheManager();
    await mgr.getPaginatedJobs({
      page: 1,
      limit: 10,
      sortBy: 'status',
      sortOrder: 'asc',
      allUsers: true,
    });

    // Exactly one fetch, carrying pagination + sort to the server.
    expect(mockGetManagedJobs).toHaveBeenCalledTimes(1);
    const arg = mockGetManagedJobs.mock.calls[0][0];
    expect(arg.page).toBe(1);
    expect(arg.limit).toBe(10);
    expect(arg.sortBy).toBe('status');
    expect(arg.sortOrder).toBe('asc');

    // No fetch may omit `limit` (that was the unbounded full-dataset prefetch).
    for (const call of mockGetManagedJobs.mock.calls) {
      expect(call[0].limit).toBeDefined();
    }
  });

  test('the unbounded prefetch helpers have been removed', () => {
    const mgr = new JobsCacheManager();
    expect(mgr._loadFullDatasetAndCacheAllPages).toBeUndefined();
    expect(mgr._kickOffBackgroundPrefetch).toBeUndefined();
  });
});
