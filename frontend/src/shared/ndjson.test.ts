import { describe, expect, it } from "vitest";
import { NdjsonError, readNdjson } from "./ndjson";

function streamOf(parts: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      parts.forEach((p) => c.enqueue(enc.encode(p)));
      c.close();
    },
  });
}
async function collect(s: ReadableStream<Uint8Array>) {
  const out = [];
  for await (const e of readNdjson(s)) out.push(e);
  return out;
}

describe("readNdjson", () => {
  it("joins lines split across reads and skips blanks", async () => {
    const a = '{"type":"error","mess';
    const b = 'age":"x"}\n\n  \n{"type":"error","message":"y"}';
    const evs = await collect(streamOf([a, b]));
    expect(evs).toEqual([
      { type: "error", message: "x" },
      { type: "error", message: "y" },
    ]);
  });
  it("throws on invalid JSON", async () => {
    await expect(collect(streamOf(["nope\n"]))).rejects.toThrow(/not JSON/);
  });
  it("throws on invalid event shape", async () => {
    await expect(collect(streamOf(['{"type":"zzz"}\n']))).rejects.toThrow(/Invalid stream event/);
  });
});

describe("readNdjson line cap", () => {
  it("throws when a line exceeds 8 MB without a newline", async () => {
    const big = "a".repeat(5 * 1024 * 1024);
    await expect(collect(streamOf([big, big]))).rejects.toThrow(NdjsonError);
    await expect(collect(streamOf([big, big]))).rejects.toThrow("Response line too large");
  });
});
