/**
 * Tests for LayoutContent's plugin-settle gate.
 *
 * The layout hides the page (renders a bare placeholder) until plugins have
 * "settled". Pages can't mount or fetch their data until then, so the gate
 * must not block longer than necessary: when PluginProvider has already
 * finished bootstrap (it sets window.__skyDashboardPluginsLoaded
 * synchronously, including when there are no plugins), the layout must render
 * children immediately rather than waiting on the 1s safety timeout.
 */
import { render, screen, act } from '@testing-library/react';

import { Layout } from '@/components/elements/layout';

// Mock heavy/irrelevant layout dependencies down to nothing.
jest.mock('@/components/elements/sidebar', () => ({
  TopBar: () => <div data-testid="topbar" />,
  SidebarProvider: ({ children }) => <>{children}</>,
}));
jest.mock('@/hooks/useMobile', () => ({ useMobile: () => false }));
jest.mock('@/components/elements/WelcomeNotification', () => ({
  WelcomeNotification: () => null,
}));
jest.mock('@/components/elements/TourButton', () => ({
  TourButton: () => null,
}));
jest.mock('@/components/elements/UpgradeBanner', () => ({
  UpgradeBanner: () => null,
}));
jest.mock('@/hooks/useUpgradeDetection', () => ({
  useUpgradeDetection: () => ({
    reportUpgrade: jest.fn(),
    clearUpgrade: jest.fn(),
  }),
  UpgradeDetectionProvider: ({ children }) => <>{children}</>,
}));
jest.mock('@/utils/apiInterceptor', () => ({
  installUpgradeInterceptor: jest.fn(),
}));
// PluginSlot renders its fallback (the default navbar layout, which renders
// children) — i.e. the no-plugin path.
jest.mock('@/plugins/PluginSlot', () => ({
  PluginSlot: ({ fallback }) => fallback,
}));

const SENTINEL = 'page-content-sentinel';

function renderLayout() {
  return render(
    <Layout>
      <div data-testid={SENTINEL} />
    </Layout>
  );
}

describe('LayoutContent plugin-settle gate', () => {
  beforeEach(() => {
    delete window.__skyDashboardPluginsLoaded;
    delete window.__skydashboardPluginsSettled;
    jest.useRealTimers();
  });

  test('renders children immediately when bootstrap already finished', () => {
    window.__skyDashboardPluginsLoaded = true;
    renderLayout();
    // No timer advance: the page must be present synchronously.
    expect(screen.getByTestId(SENTINEL)).toBeInTheDocument();
  });

  test('does not block the full timeout once plugins-loaded fires', () => {
    jest.useFakeTimers();
    renderLayout();
    // Gated: children not yet rendered.
    expect(screen.queryByTestId(SENTINEL)).not.toBeInTheDocument();
    // The event resolves the gate without advancing the 1s safety timer.
    act(() => {
      window.dispatchEvent(new CustomEvent('skydashboard:plugins-loaded'));
    });
    expect(screen.getByTestId(SENTINEL)).toBeInTheDocument();
  });

  test('falls back to the safety timeout if no event ever fires', () => {
    jest.useFakeTimers();
    renderLayout();
    expect(screen.queryByTestId(SENTINEL)).not.toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(screen.getByTestId(SENTINEL)).toBeInTheDocument();
  });
});
