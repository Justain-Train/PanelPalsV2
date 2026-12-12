export interface Settings {
  baseUrl: string;
  apiKey?: string;
  rate: number;
  followScroll: boolean;
}

export const DEFAULT_BASE_URL = "http://localhost:8000";
export const DEFAULT_RATE = 1;
export const DEFAULT_FOLLOW_SCROLL = true;
export const BASE_URL_ERROR = "Backend URL not allowed";

export async function getSettings(): Promise<Settings> {
  const raw = (await chrome.storage.local.get(["baseUrl", "apiKey", "rate", "followScroll"])) as Record<string, unknown>;
  const baseUrl = typeof raw.baseUrl === "string" && raw.baseUrl ? raw.baseUrl : DEFAULT_BASE_URL;
  const rate = typeof raw.rate === "number" && raw.rate > 0 ? raw.rate : DEFAULT_RATE;
  const followScroll = typeof raw.followScroll === "boolean" ? raw.followScroll : DEFAULT_FOLLOW_SCROLL;
  const s: Settings = { baseUrl, rate, followScroll };
  if (typeof raw.apiKey === "string" && raw.apiKey) s.apiKey = raw.apiKey;
  return s;
}

export async function saveSettings(patch: Partial<Settings>): Promise<void> {
  await chrome.storage.local.set(patch);
}

function patternMatches(pattern: string, u: URL): boolean {
  const m = /^(https?|\*):\/\/([^/]+)(\/.*)$/.exec(pattern);
  if (!m) return false;
  const [, scheme, host, path] = m as unknown as [string, string, string, string];
  const proto = u.protocol.slice(0, -1);
  if (scheme !== "*" && scheme !== proto) return false;
  if (host.startsWith("*.")) {
    const base = host.slice(2);
    if (u.host !== base && !u.host.endsWith("." + base)) return false;
  } else if (host !== "*" && host !== u.host) {
    return false;
  }
  const re = new RegExp("^" + path.split("*").map((p) => p.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*") + "$");
  return re.test(u.pathname + u.search);
}

/** True if baseUrl is http(s) and covered by the manifest's host_permissions. */
export function isBaseUrlAllowed(baseUrl: string): boolean {
  let u: URL;
  try {
    u = new URL(baseUrl);
  } catch {
    return false;
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") return false;
  if (u.username || u.password) return false;
  const perms: string[] = chrome.runtime.getManifest().host_permissions ?? [];
  const probe = new URL(u.origin + "/");
  return perms.some((p: string) => patternMatches(p, probe));
}
