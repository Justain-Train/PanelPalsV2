import { describe, expect, it, vi } from "vitest";
import { createController, isOffscreenCommand, isTrustedSender } from "./offscreen";
import type { AudioEngine } from "./offscreen/engine";

function setup() {
  const signals: AbortSignal[] = [];
  const startStream = vi.fn(async (o: { signal: AbortSignal }) => { signals.push(o.signal); });
  const engine = {
    start: vi.fn(), stop: vi.fn(), pause: vi.fn(), play: vi.fn(), seekBy: vi.fn(),
    setRate: vi.fn(), addChunk: vi.fn(), markDone: vi.fn(), fail: vi.fn(),
  };
  const ctl = createController({ engine: engine as unknown as AudioEngine, startStream: startStream as never });
  return { ctl, engine, signals, startStream };
}

const play = { kind: "OFFSCREEN_PLAY", playId: 1, chapterId: "c", imageUrls: ["u"], baseUrl: "http://x", rate: 1 };

describe("offscreen sender check", () => {
  it("accepts only our extension pages without a tab", () => {
    const id = "test-extension-id";
    vi.stubGlobal("chrome", { runtime: { id } });
    expect(isTrustedSender({ id } as chrome.runtime.MessageSender)).toBe(true);
    expect(isTrustedSender({ id, tab: { id: 1 } } as chrome.runtime.MessageSender)).toBe(false);
    expect(isTrustedSender({ id: "other" } as chrome.runtime.MessageSender)).toBe(false);
    expect(isTrustedSender({} as chrome.runtime.MessageSender)).toBe(false);
    vi.unstubAllGlobals();
  });
});

describe("offscreen controller", () => {
  it("ignores unrelated messages", () => {
    const { ctl, startStream } = setup();
    expect(ctl.handle({ kind: "OFFSCREEN_STATUS" })).toBe(false);
    expect(ctl.handle({ kind: "GET_PANELS" })).toBe(false);
    expect(ctl.handle(null)).toBe(false);
    expect(startStream).not.toHaveBeenCalled();
    expect(isOffscreenCommand({ kind: "OFFSCREEN_STOP" })).toBe(true);
  });

  it("a second PLAY aborts the first stream", () => {
    const { ctl, signals, engine } = setup();
    ctl.handle(play);
    ctl.handle({ ...play, chapterId: "d" });
    expect(signals[0]!.aborted).toBe(true);
    expect(signals[1]!.aborted).toBe(false);
    expect(engine.start).toHaveBeenCalledTimes(2);
  });

  it("STOP aborts the stream and stops the engine; controls route through", () => {
    const { ctl, signals, engine } = setup();
    ctl.handle(play);
    ctl.handle({ kind: "OFFSCREEN_PAUSE" });
    ctl.handle({ kind: "OFFSCREEN_RESUME" });
    ctl.handle({ kind: "OFFSCREEN_SEEK_BY", seconds: 10 });
    ctl.handle({ kind: "OFFSCREEN_SET_RATE", rate: 1.5 });
    ctl.handle({ kind: "OFFSCREEN_STOP" });
    expect(engine.pause).toHaveBeenCalled();
    expect(engine.play).toHaveBeenCalled();
    expect(engine.seekBy).toHaveBeenCalledWith(10);
    expect(engine.setRate).toHaveBeenCalledWith(1.5);
    expect(signals[0]!.aborted).toBe(true);
    expect(engine.stop).toHaveBeenCalled();
  });

  it("tracks the playId of the current session; PLAY stops the old session first", () => {
    const { ctl, engine } = setup();
    expect(ctl.getPlayId()).toBe(0);
    ctl.handle(play);
    expect(ctl.getPlayId()).toBe(1);
    ctl.handle({ ...play, playId: 2 });
    expect(ctl.getPlayId()).toBe(2);
    expect(engine.stop).toHaveBeenCalledTimes(2);
  });
});
