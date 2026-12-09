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
});
