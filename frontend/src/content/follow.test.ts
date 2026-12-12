import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ArtPause } from "../shared/protocol";
import { PLAYER_HOST_ID, createFollowController, targetScrollY } from "./follow";

const trust = vi.hoisted(() => ({ forced: true }));
vi.mock("./trusted", () => ({ trusted: () => trust.forced }));

const img = (top: number, clientWidth: number, naturalWidth: number) => ({
  clientWidth,
  naturalWidth,
  getBoundingClientRect: () => ({ top }) as DOMRect,
});

describe("targetScrollY", () => {
  const bbox = { left: 0, top: 1000, right: 10, bottom: 1200 };
  it("returns null when line is within the comfortable band", () => {
    expect(targetScrollY(img(0, 500, 1000), bbox, 1000, 0)).toBeNull(); // line at 550
  });
  it("scrolls to put line a third from the top", () => {
    // line at top 2000*0.5*... center 1100*0.5=550 offset; img top 1500 -> 2050 viewport
    expect(targetScrollY(img(1500, 500, 1000), bbox, 900, 100)).toBe(100 + 2050 - 300);
  });
  it("uses image top when naturalWidth is 0", () => {
    expect(targetScrollY(img(2000, 500, 0), bbox, 900, 0)).toBe(2000 - 300);
  });
  it("clamps at 0", () => {
    expect(targetScrollY(img(-800, 500, 1000), bbox, 900, 100)).toBe(0);
  });
});

describe("createFollowController", () => {
  const farImg = () => ({ clientWidth: 500, naturalWidth: 1000, getBoundingClientRect: () => ({ top: 3000 }) }) as unknown as HTMLImageElement;
  const line = (i: number, image_index = 0, bbox: { left: number; top: number; right: number; bottom: number } | null = null) => ({ line_index: i, image_index, bbox });
  let scrollTo: ReturnType<typeof vi.fn>;
  let onPaused: ReturnType<typeof vi.fn>;
  let ctl: ReturnType<typeof createFollowController>;
  let imgs: HTMLImageElement[];
  let reduced = false;

  beforeEach(() => {
    trust.forced = true;
    reduced = false;
    imgs = [farImg()];
    scrollTo = vi.fn();
    onPaused = vi.fn();
    window.scrollTo = scrollTo as unknown as typeof window.scrollTo;
    window.matchMedia = ((q: string) => ({ matches: reduced && q.includes("reduce") })) as unknown as typeof window.matchMedia;
    ctl = createFollowController({ getImages: () => imgs, onPausedChange: onPaused as unknown as (p: boolean) => void });
  });
  afterEach(() => ctl.dispose());

  it("scrolls once per new line, not on repeat", () => {
    ctl.onActiveLine(line(1));
    ctl.onActiveLine(line(1));
    expect(scrollTo).toHaveBeenCalledTimes(1);
    expect(scrollTo.mock.calls[0]![0]).toMatchObject({ behavior: "smooth" });
    ctl.onActiveLine(line(2));
    expect(scrollTo).toHaveBeenCalledTimes(2);
  });

  it("does not scroll when disabled; null line ignored", () => {
    ctl.setEnabled(false);
    ctl.onActiveLine(line(1));
    ctl.onActiveLine(null);
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("trusted wheel pauses and stops scrolling", () => {
    window.dispatchEvent(new Event("wheel"));
    expect(onPaused).toHaveBeenCalledWith(true);
    expect(ctl.isPaused()).toBe(true);
    ctl.onActiveLine(line(1));
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("untrusted wheel is ignored", () => {
    trust.forced = false;
    window.dispatchEvent(new Event("wheel"));
    expect(onPaused).not.toHaveBeenCalled();
    expect(ctl.isPaused()).toBe(false);
  });

  it("keydown from player host is ignored; Space on page pauses", () => {
    const host = document.createElement("div");
    host.id = PLAYER_HOST_ID;
    document.body.append(host);
    host.dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, composed: true }));
    expect(ctl.isPaused()).toBe(false);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "a", bubbles: true }));
    expect(ctl.isPaused()).toBe(false);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true }));
    expect(ctl.isPaused()).toBe(true);
    host.remove();
  });

  it("reduced motion uses behavior auto", () => {
    reduced = true;
    ctl.onActiveLine(line(1));
    expect(scrollTo.mock.calls[0]![0]).toMatchObject({ behavior: "auto" });
  });

  it("resume unpauses and re-scrolls on the same line", () => {
    ctl.onActiveLine(line(1));
    window.dispatchEvent(new Event("touchmove"));
    ctl.resume();
    expect(onPaused).toHaveBeenLastCalledWith(false);
    ctl.onActiveLine(line(1));
    expect(scrollTo).toHaveBeenCalledTimes(2);
  });

  it("missing image and null bbox are safe", () => {
    expect(() => ctl.onActiveLine(line(1, 9))).not.toThrow();
    expect(scrollTo).not.toHaveBeenCalled();
    ctl.onActiveLine(line(2, 0, null));
    expect(scrollTo).toHaveBeenCalledTimes(1);
  });

  it("dispose removes listeners", () => {
    ctl.dispose();
    window.dispatchEvent(new Event("wheel"));
    expect(ctl.isPaused()).toBe(false);
  });

  describe("art pause glide", () => {
    let now = 0;
    let cbs: Map<number, FrameRequestCallback>;
    let nextId = 1;
    const frame = (dt: number) => {
      now += dt;
      const all = [...cbs.entries()];
      cbs.clear();
      for (const [, cb] of all) cb(now);
    };
    const ap = (o: Partial<ArtPause> = {}): ArtPause => ({
      toLine: line(5), startMs: 0, endMs: 1000, positionMs: 0, rate: 1, playing: true, ...o,
    });
    const lastTop = () => (scrollTo.mock.calls.at(-1)![0] as { top: number }).top;

    beforeEach(() => {
      now = 0;
      nextId = 1;
      cbs = new Map();
      vi.spyOn(performance, "now").mockImplementation(() => now);
      vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
        cbs.set(nextId, cb);
        return nextId++;
      });
      vi.stubGlobal("cancelAnimationFrame", (id: number) => void cbs.delete(id));
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    });
    afterEach(() => {
      vi.useRealTimers();
      vi.unstubAllGlobals();
      vi.restoreAllMocks();
    });
    // target: img top 3000, viewport 768 (jsdom), scrollY 0 -> 3000 - 768/3
    const END = 3000 - Math.round(window.innerHeight / 3 * 1e6) / 1e6;

    it("glides to B's target and ends there", () => {
      ctl.onArtPause(ap());
      frame(500);
      expect(lastTop()).toBeCloseTo(END / 2, 3);
      frame(600);
      expect(lastTop()).toBeCloseTo(END, 3);
      expect(cbs.size).toBe(0);
    });

    it("1.5x rate reaches the end sooner", () => {
      ctl.onArtPause(ap({ rate: 1.5 }));
      frame(667);
      expect(lastTop()).toBeCloseTo(END, 0);
      expect(cbs.size).toBe(0);
    });

    it("trusted wheel stops the glide", () => {
      ctl.onArtPause(ap());
      frame(200);
      const n = scrollTo.mock.calls.length;
      window.dispatchEvent(new Event("wheel"));
      frame(200);
      expect(scrollTo.mock.calls.length).toBe(n);
      expect(cbs.size).toBe(0);
    });

    it("playing:false and null stop the glide", () => {
      ctl.onArtPause(ap());
      frame(100);
      ctl.onArtPause(ap({ playing: false }));
      expect(cbs.size).toBe(0);
      ctl.onArtPause(null);
      ctl.onArtPause(ap());
      frame(100);
      const n = scrollTo.mock.calls.length;
      ctl.onArtPause(null);
      frame(100);
      expect(scrollTo.mock.calls.length).toBe(n);
    });

    it("same toLine repeated does not restart", () => {
      ctl.onArtPause(ap());
      frame(500);
      const from = lastTop();
      ctl.onArtPause(ap({ positionMs: 500 }));
      frame(100);
      expect(lastTop()).toBeGreaterThan(from);
      expect(lastTop()).toBeCloseTo(END * 0.6, 3);
    });

    it("reduced motion: no scroll until endMs, then one jump", () => {
      reduced = true;
      ctl.onArtPause(ap());
      expect(cbs.size).toBe(0);
      vi.advanceTimersByTime(999);
      expect(scrollTo).not.toHaveBeenCalled();
      vi.advanceTimersByTime(2);
      expect(scrollTo).toHaveBeenCalledTimes(1);
      expect(lastTop()).toBeCloseTo(END, 3);
    });

    it("missing target image is safe", () => {
      imgs = [];
      expect(() => ctl.onArtPause(ap())).not.toThrow();
      expect(cbs.size).toBe(0);
    });

    it("stops on dispose", () => {
      ctl.onArtPause(ap());
      ctl.dispose();
      expect(cbs.size).toBe(0);
    });

    it("B becoming active after the glide does not scroll again", () => {
      ctl.onArtPause(ap());
      frame(1100);
      const n = scrollTo.mock.calls.length;
      // Image has now been scrolled into the band.
      imgs = [{ clientWidth: 500, naturalWidth: 1000, getBoundingClientRect: () => ({ top: 256 }) } as unknown as HTMLImageElement];
      ctl.onActiveLine(line(5));
      expect(scrollTo.mock.calls.length).toBe(n);
    });
  });
});
