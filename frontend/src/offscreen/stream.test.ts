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
      if (url.endsWith("/lookup")) return new Response("{}", { status: 404 });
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
      url.startsWith("https://img.pstatic.net/") ? new Response("x") : url.endsWith("/lookup") ? new Response("{}", { status: 404 }) : new Response(JSON.stringify({ detail: "Too many images" }), { status: 413 })));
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

  describe("cache lookup", () => {
    const run = (extra: Partial<Parameters<typeof startChapterStream>[0]> = {}) => {
      const events: StreamEvent[] = [];
      return startChapterStream({
        baseUrl: "http://h", apiKey: "k", chapterId: "c",
        imageUrls: ["https://img.pstatic.net/0", "https://img.pstatic.net/1"],
        signal: new AbortController().signal, onEvent: (e) => events.push(e), ...extra,
      }).then(() => events);
    };
    const stub = (lookup: () => Response | Promise<Response>) => {
      const calls: { url: string; init?: RequestInit }[] = [];
      vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
        calls.push({ url, init });
        if (url.startsWith("https://img.pstatic.net/")) return new Response(url.slice(-1));
        if (url.endsWith("/lookup")) return lookup();
        return ndjson(['{"type":"done","chunk_count":0,"duration_ms":0}']);
      }));
      return calls;
    };
    const done = '{"type":"done","chunk_count":0,"duration_ms":0,"cached":true}';

    it("hit skips upload and sends lowercase hex hashes in order", async () => {
      const calls = stub(() => ndjson([done]));
      const events = await run();
      expect(events.map((e) => e.type)).toEqual(["done"]);
      expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(false);
      const lk = calls.find((c) => c.url.endsWith("/lookup"))!;
      expect((lk.init!.headers as Record<string, string>)["X-API-Key"]).toBe("k");
      const body = JSON.parse(lk.init!.body as string) as { chapter_id: string; image_hashes: string[] };
      expect(body.chapter_id).toBe("c");
      expect(body.image_hashes).toEqual([
        "5feceb66ffc86f38d952786c6d696c79c2dbc239dd4e91b46729d73a27fb57e9",
        "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b",
      ]);
    });

    it("404 uploads", async () => {
      const calls = stub(() => new Response("{}", { status: 404 }));
      const events = await run();
      expect(events.map((e) => e.type)).toEqual(["done"]);
      expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(true);
    });

    it("500 and network error fall back to upload", async () => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      let calls = stub(() => new Response("", { status: 500 }));
      await run();
      expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(true);
      calls = stub(() => { throw new TypeError("net"); });
      await run();
      expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(true);
    });

    it("abort during lookup propagates", async () => {
      const ac = new AbortController();
      const calls = stub(() => { ac.abort(); throw new DOMException("aborted", "AbortError"); });
      await expect(run({ signal: ac.signal })).rejects.toThrow();
      expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(false);
    });

    describe("202 building", () => {
      const fastRetry = () => {
        const real = globalThis.setTimeout;
        vi.spyOn(globalThis, "setTimeout").mockImplementation(((fn: () => void, ms?: number) =>
          real(fn, ms === 2000 ? 0 : ms)) as unknown as typeof setTimeout);
      };
      const building = () => new Response('{"status":"building"}', { status: 202 });
      afterEach(() => vi.restoreAllMocks());

      it("202 then 200 replays without upload", async () => {
        fastRetry();
        let n = 0;
        const calls = stub(() => (++n < 3 ? building() : ndjson([done])));
        const events = await run();
        expect(n).toBe(3);
        expect(events.map((e) => e.type)).toEqual(["done"]);
        expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(false);
      });

      it("202 then 404 uploads", async () => {
        fastRetry();
        let n = 0;
        const calls = stub(() => (++n < 2 ? building() : new Response("{}", { status: 404 })));
        const events = await run();
        expect(n).toBe(2);
        expect(events.map((e) => e.type)).toEqual(["done"]);
        expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(true);
      });

      it("abort during the 202 wait stops without upload", async () => {
        const ac = new AbortController();
        const calls = stub(() => { setTimeout(() => ac.abort(), 20); return building(); });
        await expect(run({ signal: ac.signal })).rejects.toBeDefined();
        expect(calls.filter((c) => c.url.endsWith("/lookup")).length).toBe(1);
        expect(calls.some((c) => c.url.endsWith("/process/chapter/stream"))).toBe(false);
      });
    });
  });
});
