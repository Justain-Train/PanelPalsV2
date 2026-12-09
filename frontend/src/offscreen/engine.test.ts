import { beforeEach, describe, expect, it, vi } from "vitest";
import { AudioEngine, clampRate } from "./engine";
import type { ChunkEvent } from "../shared/protocol";

class FakeSB {
  mode = "";
  updating = false;
  ranges: Array<[number, number]> = [];
  listeners: Record<string, Array<() => void>> = {};
  appended: ArrayBuffer[] = [];
  concurrent = 0;
  maxConcurrent = 0;
  nextEnd = 1; // seconds the next append adds
  abort = vi.fn();
  addEventListener(n: string, f: () => void) { (this.listeners[n] ??= []).push(f); }
  get buffered() {
    const r = this.ranges;
    return { length: r.length, start: (i: number) => r[i]![0], end: (i: number) => r[i]![1] };
  }
  appendBuffer(b: ArrayBuffer) {
    this.concurrent++;
    this.maxConcurrent = Math.max(this.maxConcurrent, this.concurrent);
    if (this.updating) throw new Error("overlap");
    this.updating = true;
    this.appended.push(b);
  }
  finish() {
    const end = (this.ranges[0]?.[1] ?? 0) + this.nextEnd;
    this.ranges = [[0, end]];
    this.updating = false;
    this.concurrent--;
    this.listeners.updateend?.forEach((f) => f());
  }
}

let ms: FakeMS;
class FakeMS {
  readyState = "open";
  sb = new FakeSB();
  listeners: Record<string, Array<() => void>> = {};
  endOfStream = vi.fn(() => { this.readyState = "ended"; });
  constructor() { ms = this; }
  addEventListener(n: string, f: () => void) { (this.listeners[n] ??= []).push(f); }
  addSourceBuffer() { return this.sb; }
  open() { this.listeners.sourceopen?.forEach((f) => f()); }
}

function fakeAudio() {
  const a = {
    currentTime: 0, paused: true, ended: false, playbackRate: 1, preservesPitch: false, src: "",
    play: vi.fn(async () => { a.paused = false; }),
    pause: vi.fn(() => { a.paused = true; }),
    load: vi.fn(),
    removeAttribute: vi.fn(() => { a.src = ""; }),
    getAttribute: () => a.src,
    addEventListener: vi.fn(),
  };
  return a;
}

const chunk = (index: number): ChunkEvent => ({
  type: "chunk", index, audio_b64: btoa("abc"), duration_ms: 1000,
  lines: [{ line_index: index, image_index: 0, bbox: null, kind: "dialogue", start_ms: 100, end_ms: 400 }],
});

describe("AudioEngine", () => {
  let audio: ReturnType<typeof fakeAudio>;
  let engine: AudioEngine;
  let statuses: string[];
  beforeEach(() => {
    vi.stubGlobal("MediaSource", FakeMS);
    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    audio = fakeAudio();
    statuses = [];
    engine = new AudioEngine((s) => statuses.push(s.status), () => audio as unknown as HTMLAudioElement);
    engine.start(1);
    ms.open();
  });

  it("serializes appends and records chunk starts from buffered end", () => {
    engine.addChunk(chunk(0));
    engine.addChunk(chunk(1));
    expect(ms.sb.mode).toBe("sequence");
    expect(ms.sb.appended).toHaveLength(1);
    ms.sb.nextEnd = 0.97; // actual audio length differs from duration_ms
    ms.sb.finish();
    expect(ms.sb.appended).toHaveLength(2);
    ms.sb.finish();
    expect(engine.chunkStartTimes).toEqual([0, 970]);
    expect(ms.sb.maxConcurrent).toBe(1);
    expect(engine.timeline.activeLineAt(1100)?.line_index).toBe(1);
  });

  it("clamps seeks to buffered range", () => {
    engine.addChunk(chunk(0));
    ms.sb.nextEnd = 5;
    ms.sb.finish();
    audio.currentTime = 4;
    engine.seekBy(30);
    expect(audio.currentTime).toBe(5);
    engine.seekBy(-60);
    expect(audio.currentTime).toBe(0);
  });

  it("bounds the playback rate", () => {
    engine.setRate(5);
    expect(audio.playbackRate).toBe(2);
    engine.setRate(0.1);
    expect(audio.playbackRate).toBe(0.75);
    expect(audio.preservesPitch).toBe(true);
    expect(clampRate(NaN)).toBe(1);
  });

  it("ends stream only after done and queue drained", () => {
    engine.addChunk(chunk(0));
    engine.markDone();
    expect(ms.endOfStream).not.toHaveBeenCalled();
    ms.sb.finish();
    expect(ms.endOfStream).toHaveBeenCalledTimes(1);
  });

  it("stop aborts, revokes URL and resets", () => {
    engine.addChunk(chunk(0));
    engine.stop();
    expect(ms.sb.abort).toHaveBeenCalled();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:x");
    expect(engine.chunkStartTimes).toEqual([]);
    expect(statuses.at(-1)).toBe("idle");
  });

  it("seeks to startMs once buffered past it", () => {
    engine.start(1, 2500);
    ms.open();
    engine.addChunk(chunk(0));
    ms.sb.nextEnd = 1;
    ms.sb.finish();
    expect(audio.currentTime).toBe(0);
    engine.addChunk(chunk(1));
    ms.sb.nextEnd = 3;
    ms.sb.finish();
    expect(audio.currentTime).toBe(2.5);
  });
});
