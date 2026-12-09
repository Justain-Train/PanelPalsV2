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

async function sha256Hex(blob: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

const LOOKUP_RETRY_MS = 2000;
const LOOKUP_MAX_WAIT_MS = 5 * 60 * 1000;

function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

/** Ask the server for a cached replay. Returns the NDJSON body on a hit, null otherwise (never throws except abort). */
async function lookupCached(
  base: string,
  headers: Record<string, string>,
  chapterId: string,
  blobs: Blob[],
  signal: AbortSignal,
  touch: () => void = () => {},
): Promise<ReadableStream<Uint8Array> | null> {
  try {
    const hashes = await Promise.all(blobs.map(sha256Hex));
    signal.throwIfAborted();
    const deadline = Date.now() + LOOKUP_MAX_WAIT_MS;
    for (;;) {
      const res = await fetch(`${base}/process/chapter/lookup`, {
        method: "POST",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify({ chapter_id: chapterId, image_hashes: hashes }),
        signal,
      });
      touch();
      if (res.status === 200 && res.body) return res.body;
      if (res.status === 202 && Date.now() < deadline) {
        // Another request is building this chapter: wait for it instead of paying twice
        await abortableSleep(LOOKUP_RETRY_MS, signal);
        touch();
        continue;
      }
      if (res.status !== 404 && res.status !== 202) {
        console.warn(`Cache lookup failed (HTTP ${res.status}); uploading`);
      }
      return null;
    }
  } catch (e) {
    signal.throwIfAborted();
    console.warn("Cache lookup failed; uploading", e);
    return null;
  }
}

export const STREAM_IDLE_TIMEOUT_MS = 60000;
export const LOST_CONNECTION_ERROR = "Lost connection to the server";
export const IDLE_TIMEOUT_ERROR = "Server stopped responding";

/** Feed events to onEvent; throws if the body ends without a done/error event. */
async function consume(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  touch: () => void,
  onEvent: (e: StreamEvent) => void,
): Promise<void> {
  const watched = body.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        touch();
        controller.enqueue(chunk);
      },
    }),
  );
  let finished = false;
  for await (const ev of readNdjson(watched)) {
    signal.throwIfAborted();
    if (ev.type === "done" || ev.type === "error") finished = true;
    onEvent(ev);
  }
  signal.throwIfAborted();
  if (!finished) throw new Error(LOST_CONNECTION_ERROR);
}

export async function startChapterStream(opts: StreamOptions): Promise<void> {
  const { baseUrl, apiKey, chapterId, onEvent } = opts;
  const imageUrls = sanitizePanelUrls(opts.imageUrls);
  if (imageUrls.length === 0) throw new Error("No valid panel images");
  const blobs = await fetchImages(imageUrls, opts.signal);
  opts.signal.throwIfAborted();

  const ctl = new AbortController();
  const signal = ctl.signal;
  const onUserAbort = () => ctl.abort(opts.signal.reason);
  opts.signal.addEventListener("abort", onUserAbort, { once: true });
  let idleHit = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const touch = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      idleHit = true;
      ctl.abort();
    }, STREAM_IDLE_TIMEOUT_MS);
  };

  try {
    touch();
    const base = baseUrl.replace(/\/+$/, "");
    const headers: Record<string, string> = {};
    if (apiKey) headers["X-API-Key"] = apiKey;

    const cached = await lookupCached(base, headers, chapterId, blobs, signal, touch);
    if (cached) {
      touch();
      return await consume(cached, signal, touch, onEvent);
    }
    signal.throwIfAborted();

    const form = new FormData();
    form.append("chapter_id", chapterId);
    blobs.forEach((b, i) => form.append("images", b, `panel-${i}`));

    touch();
    const res = await fetch(`${base}/process/chapter/stream`, {
      method: "POST",
      body: form,
      headers,
      signal,
    });
    touch();
    if (res.status !== 200) throw new Error(await describeHttpError(res));
    if (!res.body) throw new Error("Server returned an empty response");

    await consume(res.body, signal, touch, onEvent);
  } catch (e) {
    if (idleHit && !opts.signal.aborted) throw new Error(IDLE_TIMEOUT_ERROR);
    throw e;
  } finally {
    clearTimeout(timer);
    opts.signal.removeEventListener("abort", onUserAbort);
  }
}
