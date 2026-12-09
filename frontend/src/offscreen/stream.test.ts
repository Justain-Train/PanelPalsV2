import { afterEach, describe, expect, it, vi } from "vitest";
import { startChapterStream } from "./stream";
import type { StreamEvent } from "../shared/protocol";

const enc = new TextEncoder();
function ndjson(lines: string[]) {
  return new Response(new ReadableStream({ start(c) { c.enqueue(enc.encode(lines.join("\n") + "\n")); c.close(); } }), { status: 200 });
}
afterEach(() => vi.unstubAllGlobals());

describe("startChapterStream", () => {
  it("preserves image order, sends headers, delivers events", async () => {
    const calls: { url: string; init?: RequestInit }[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, init });
      if (url.startsWith("https://img.pstatic.net/")) {
        const n = Number(url.split("/")[3]);
        await new Promise((r) => setTimeout(r, (10 - n) * 2));
        return new Response(String(n));
      }
      return ndjson(['{"type":"error","message":"m"}', '{"type":"done","chunk_count":0,"duration_ms":0}']);
    }));
    const urls = Array.from({ length: 9 }, (_, i) => `https://img.pstatic.net/${i}`);
    const events: StreamEvent[] = [];
    await startChapterStream({
      baseUrl: "http://localhost:8000/", apiKey: "k", chapterId: "t1-e1", imageUrls: urls,
      signal: new AbortController().signal, onEvent: (e) => events.push(e),
    });
    const post = calls[calls.length - 1]!;
    expect(post.url).toBe("http://localhost:8000/process/chapter/stream");
    expect((post.init!.headers as Record<string, string>)["X-API-Key"]).toBe("k");
    const form = post.init!.body as FormData;
    expect(form.get("chapter_id")).toBe("t1-e1");
    const files = form.getAll("images") as File[];
    expect(await Promise.all(files.map((f) => f.text()))).toEqual(urls.map((_, i) => String(i)));
    expect(events.map((e) => e.type)).toEqual(["error", "done"]);
  });

  it("maps 4xx detail", async () => {
    vi.stubGlobal("fetch", vi.fn(async (url: string) =>
      url.startsWith("https://img.pstatic.net/") ? new Response("x") : new Response(JSON.stringify({ detail: "Too many images" }), { status: 413 })));
    await expect(startChapterStream({
      baseUrl: "http://h", chapterId: "c", imageUrls: ["https://img.pstatic.net/0"],
      signal: new AbortController().signal, onEvent: () => undefined,
    })).rejects.toThrow("Server error (413): Too many images");
  });

  it("names panel index on image failure", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 403 })));
    await expect(startChapterStream({
      baseUrl: "http://h", chapterId: "c", imageUrls: ["https://img.pstatic.net/0"],
      signal: new AbortController().signal, onEvent: () => undefined,
    })).rejects.toThrow("Failed to load panel 1 (HTTP 403)");
  });

  it("stops on abort", async () => {
    const ac = new AbortController();
    const f = vi.fn(async () => new Response("x"));
    vi.stubGlobal("fetch", f);
    ac.abort();
    await expect(startChapterStream({
      baseUrl: "http://h", chapterId: "c", imageUrls: ["https://img.pstatic.net/0", "https://img.pstatic.net/1"],
      signal: ac.signal, onEvent: () => undefined,
    })).rejects.toThrow();
    expect(f).not.toHaveBeenCalled();
  });
});
