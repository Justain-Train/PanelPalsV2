import { vi } from "vitest";

function memArea() {
  const data: Record<string, unknown> = {};
  return {
    data,
    get: vi.fn(async (keys?: string | string[]) => {
      const list = keys === undefined ? Object.keys(data) : Array.isArray(keys) ? keys : [keys];
      const out: Record<string, unknown> = {};
      for (const k of list) if (k in data) out[k] = structuredClone(data[k]);
      return out;
    }),
    set: vi.fn(async (items: Record<string, unknown>) => {
      for (const [k, v] of Object.entries(items)) data[k] = structuredClone(v);
    }),
  };
}

export function installChromeStub() {
  let hasDoc = false;
  const stub = {
    runtime: {
      id: "test-extension-id",
      onMessage: { addListener: vi.fn() },
      onInstalled: { addListener: vi.fn() },
      onStartup: { addListener: vi.fn() },
      sendMessage: vi.fn().mockResolvedValue(undefined),
      getManifest: vi.fn(() => ({
        host_permissions: ["https://www.webtoons.com/*", "https://*.pstatic.net/*", "http://localhost:8000/*"],
      })),
    },
    declarativeNetRequest: { updateSessionRules: vi.fn().mockResolvedValue(undefined) },
    storage: { local: memArea(), session: memArea() },
    offscreen: {
      hasDocument: vi.fn(async () => hasDoc),
      createDocument: vi.fn(async () => {
        await Promise.resolve();
        hasDoc = true;
      }),
    },
    tabs: {
      query: vi.fn().mockResolvedValue([]),
      sendMessage: vi.fn().mockResolvedValue(undefined),
      onRemoved: { addListener: vi.fn() },
      onUpdated: { addListener: vi.fn() },
    },
  };
  (globalThis as unknown as { chrome: unknown }).chrome = stub;
  return stub;
}
