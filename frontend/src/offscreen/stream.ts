import { sanitizePanelUrls } from "../shared/panelUrls";
import { readNdjson } from "../shared/ndjson";
import type { StreamEvent } from "../shared/protocol";

export interface StreamOptions {
  baseUrl: string;
  apiKey?: string;
  chapterId: string;
  imageUrls: string[];
  signal: AbortSignal;
  onEvent: (e: StreamEvent) => void;
}

const IMAGE_CONCURRENCY = 6;

async function fetchImages(urls: string[], signal: AbortSignal): Promise<Blob[]> {
  const out: Blob[] = new Array(urls.length);
  let next = 0;
  async function worker(): Promise<void> {
    while (next < urls.length) {
      const i = next++;
      signal.throwIfAborted();
      const res = await fetch(urls[i] as string, { signal });
      if (!res.ok) throw new Error(`Failed to load panel ${i + 1} (HTTP ${res.status})`);
      out[i] = await res.blob();
    }
  }
  const workers = Array.from({ length: Math.min(IMAGE_CONCURRENCY, urls.length) }, worker);
  await Promise.all(workers);
  return out;
}

async function describeHttpError(res: Response): Promise<string> {
  let detail = "";
  try {
    const j: unknown = await res.json();
    const d = (j as { detail?: unknown } | null)?.detail;
    if (typeof d === "string") detail = d.slice(0, 200);
  } catch {
    // non-JSON body
  }
  return detail ? `Server error (${res.status}): ${detail}` : `Server error (${res.status})`;
}

export async function startChapterStream(opts: StreamOptions): Promise<void> {
  const { baseUrl, apiKey, chapterId, signal, onEvent } = opts;
  const imageUrls = sanitizePanelUrls(opts.imageUrls);
  if (imageUrls.length === 0) throw new Error("No valid panel images");
  const blobs = await fetchImages(imageUrls, signal);
  signal.throwIfAborted();

  const form = new FormData();
  form.append("chapter_id", chapterId);
  blobs.forEach((b, i) => form.append("images", b, `panel-${i}`));

  const headers: Record<string, string> = {};
  if (apiKey) headers["X-API-Key"] = apiKey;

  const res = await fetch(`${baseUrl.replace(/\/+$/, "")}/process/chapter/stream`, {
    method: "POST",
    body: form,
    headers,
    signal,
  });
  if (res.status !== 200) throw new Error(await describeHttpError(res));
  if (!res.body) throw new Error("Server returned an empty response");

  for await (const ev of readNdjson(res.body)) {
    signal.throwIfAborted();
    onEvent(ev);
  }
}
