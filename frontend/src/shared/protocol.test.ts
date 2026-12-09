import { describe, expect, it } from "vitest";
import { isStreamEvent } from "./protocol";

describe("isStreamEvent", () => {
  it("accepts valid events", () => {
    expect(isStreamEvent({ type: "chunk", index: 0, audio_b64: "", duration_ms: 1, lines: [] })).toBe(true);
    expect(isStreamEvent({ type: "done", chunk_count: 1, duration_ms: 1, bubble_count: 0, missing_lines: [] })).toBe(true);
    expect(isStreamEvent({ type: "error", message: "x" })).toBe(true);
  });
  it("rejects invalid input", () => {
    expect(isStreamEvent(null)).toBe(false);
    expect(isStreamEvent({ type: "chunk" })).toBe(false);
    expect(isStreamEvent({ type: "other" })).toBe(false);
  });
});
