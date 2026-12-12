import { describe, expect, it } from "vitest";
import { Timeline } from "./timeline";

const line = (i: number, img: number, s: number, e: number) => ({
  line_index: i, image_index: img, bbox: null, kind: "dialogue", start_ms: s, end_ms: e,
});

describe("Timeline", () => {
  it("offsets lines by actual chunk start and finds active lines", () => {
    const t = new Timeline();
    t.addChunk(0, 1000, [line(0, 0, 0, 500), line(1, 0, 600, 900)]);
    t.addChunk(1040, 1000, [line(2, 1, 0, 400)]);
    expect(t.activeLineAt(0)?.line_index).toBe(0);
    expect(t.activeLineAt(499)?.line_index).toBe(0);
    expect(t.activeLineAt(500)).toBeNull();
    expect(t.activeLineAt(700)?.line_index).toBe(1);
    expect(t.activeLineAt(1000)).toBeNull();
    expect(t.activeLineAt(1040)?.line_index).toBe(2);
    expect(t.activeLineAt(1440)).toBeNull();
    expect(t.activeLineAt(-5)).toBeNull();
    expect(t.durationMs).toBe(2040);
  });

  it("reports panel progress and clears", () => {
    const t = new Timeline();
    t.addChunk(0, 1000, [line(0, 0, 0, 100), line(1, 3, 200, 300)]);
    expect(t.panelProgress(50)).toBe(0);
    expect(t.panelProgress(250)).toBe(3);
    expect(t.activeAt(250)).toEqual({ line_index: 1, image_index: 3, bbox: null });
    t.clear();
    expect(t.size).toBe(0);
    expect(t.panelProgress(250)).toBe(-1);
    expect(t.activeLineAt(250)).toBeNull();
  });

  describe("artPauseAt", () => {
    const ap = (i: number, s: number, e: number, pause?: number) => ({ ...line(i, i, s, e), art_pause_ms: pause });
    const mk = () => {
      const t = new Timeline();
      t.addChunk(0, 5000, [ap(0, 0, 500), ap(1, 2000, 2500, 1200), ap(2, 2600, 2900, 0)]);
      return t;
    };
    it("returns the gap inside it", () => {
      const r = mk().artPauseAt(1000, 1.5, true);
      expect(r).toMatchObject({ startMs: 500, endMs: 2000, positionMs: 1000, rate: 1.5, playing: true });
      expect(r?.toLine.line_index).toBe(1);
    });
    it("null before the gap, at B.start, and when art is 0", () => {
      const t = mk();
      expect(t.artPauseAt(300, 1, true)).toBeNull();
      expect(t.artPauseAt(2000, 1, true)).toBeNull();
      expect(t.artPauseAt(2550, 1, true)).toBeNull();
      expect(t.artPauseAt(9999, 1, true)).toBeNull();
    });
    it("first line uses start - pause, clamped at 0", () => {
      const t = new Timeline();
      t.addChunk(0, 5000, [ap(0, 1000, 1500, 600)]);
      expect(t.artPauseAt(500, 1, false)).toMatchObject({ startMs: 400, endMs: 1000, playing: false });
      const u = new Timeline();
      u.addChunk(0, 5000, [ap(0, 300, 500, 600)]);
      expect(u.artPauseAt(0, 1, true)?.startMs).toBe(0);
    });
  });
});
