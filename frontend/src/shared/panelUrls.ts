export const MAX_PANELS = 200;
const ALLOWED_HOST = "pstatic.net";

/** Keep only https panel URLs on pstatic.net (or subdomains); dedupe in order; cap at MAX_PANELS. */
export function sanitizePanelUrls(urls: unknown): string[] {
  if (!Array.isArray(urls)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of urls) {
    if (typeof raw !== "string") continue;
    let u: URL;
    try {
      u = new URL(raw);
    } catch {
      continue;
    }
    if (u.protocol !== "https:") continue;
    const h = u.hostname.toLowerCase();
    if (h !== ALLOWED_HOST && !h.endsWith(`.${ALLOWED_HOST}`)) continue;
    if (seen.has(u.href)) continue;
    seen.add(u.href);
    out.push(u.href);
    if (out.length >= MAX_PANELS) break;
  }
  return out;
}
