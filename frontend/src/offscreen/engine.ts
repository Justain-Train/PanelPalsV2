import type { ActiveLine, ChunkEvent, OffscreenStatusMessage, OffscreenStatusName } from "../shared/protocol";
import { Timeline } from "./timeline";

export const MIN_RATE = 0.75;
export const MAX_RATE = 2;
const STATUS_INTERVAL_MS = 250;

export type EngineStatus = Omit<OffscreenStatusMessage, "kind" | "playId">;

function b64ToBytes(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class AudioEngine {
  readonly timeline = new Timeline();
  private audio: HTMLAudioElement;
  private ms: MediaSource | null = null;
  private sb: SourceBuffer | null = null;
  private url: string | null = null;
  private queue: ArrayBuffer[] = [];
  private appending = false;
  private pending: Array<() => void> = []; // run once the SourceBuffer exists
  private done = false;
  private ended = false;
  private chunks = 0;
  private status: OffscreenStatusName = "idle";
  private errorMessage: string | undefined;
  private rate = 1;
  private wantPlay = true;
  private startMs: number | undefined;
  private lastEmit = 0;
  private lastKey = "";
  private chunkStarts: number[] = [];

  constructor(
    private onStatus: (s: EngineStatus) => void,
    private createAudio: () => HTMLAudioElement = () => new Audio(),
  ) {
    this.audio = this.createAudio();
    this.bindAudio();
  }

  private bindAudio(): void {
    const a = this.audio;
    a.addEventListener("timeupdate", () => this.refresh(false));
    a.addEventListener("waiting", () => this.refresh(true));
    a.addEventListener("playing", () => this.refresh(true));
    a.addEventListener("pause", () => this.refresh(true));
    a.addEventListener("ended", () => {
      this.ended = true;
      this.refresh(true);
    });
  }

  get chunkStartTimes(): readonly number[] {
    return this.chunkStarts;
  }

  /** Begin a fresh session (resets any previous one). */
  start(rate: number, startMs?: number): void {
    this.stop();
    this.done = false;
    this.ended = false;
    this.wantPlay = true;
    this.startMs = startMs && startMs > 0 ? startMs : undefined;
    this.rate = clampRate(rate);
    this.status = "loading";
    const ms = new MediaSource();
    this.ms = ms;
    this.url = URL.createObjectURL(ms);
    ms.addEventListener("sourceopen", () => {
      if (this.ms !== ms) return;
      const sb = ms.addSourceBuffer("audio/mpeg");
      sb.mode = "sequence";
      sb.addEventListener("updateend", () => {
        this.appending = false;
        this.pump();
      });
      this.sb = sb;
      const p = this.pending;
      this.pending = [];
      p.forEach((f) => f());
      this.pump();
    });
    this.audio.src = this.url;
    this.audio.preservesPitch = true;
    this.audio.playbackRate = this.rate;
    void this.audio.play?.()?.catch?.(() => {});
    this.refresh(true);
  }

  addChunk(ev: ChunkEvent): void {
    this.chunks++;
    const bytes = b64ToBytes(ev.audio_b64);
    const buf = bytes.buffer;
    this.queue.push(buf);
    // Record actual start at the moment this chunk is dequeued (buffered end before append).
    this.queueMeta.push({ ev });
    this.pump();
    this.refresh(true);
  }

  private queueMeta: Array<{ ev: ChunkEvent }> = [];

  private bufferedEnd(): number {
    const sb = this.sb;
    if (!sb || sb.buffered.length === 0) return 0;
    return sb.buffered.end(sb.buffered.length - 1);
  }

  private pump(): void {
    const sb = this.sb;
    if (!sb || this.appending || sb.updating) return;
    const next = this.queue.shift();
    if (next) {
      const meta = this.queueMeta.shift() as { ev: ChunkEvent };
      const startSec = this.bufferedEnd();
      const startMs = startSec * 1000;
      this.chunkStarts.push(startMs);
      this.timeline.addChunk(startMs, meta.ev.duration_ms, meta.ev.lines);
      this.appending = true;
      try {
        sb.appendBuffer(next);
      } catch {
        this.appending = false;
        this.fail("Audio playback failed");
      }
      return;
    }
    this.maybeEnd();
  }

  private maybeEnd(): void {
    const ms = this.ms;
    if (this.done && ms && ms.readyState === "open" && this.queue.length === 0 && !this.appending) {
      try {
        ms.endOfStream();
      } catch {
        // already closed
      }
    }
    this.afterAppend();
  }

  private afterAppend(): void {
    if (this.startMs !== undefined && this.bufferedEnd() * 1000 > this.startMs) {
      this.audio.currentTime = this.startMs / 1000;
      this.startMs = undefined;
    }
    this.refresh(true);
  }

  markDone(): void {
    this.done = true;
    this.pump();
  }

  fail(message: string): void {
    this.teardown(); // full reset so a later start() begins clean
    this.status = "error";
    this.errorMessage = message;
    this.emit();
  }

  play(): void {
    this.wantPlay = true;
    void this.audio.play?.()?.catch?.(() => {});
    this.refresh(true);
  }

  pause(): void {
    this.wantPlay = false;
    this.audio.pause();
    this.refresh(true);
  }

  seekBy(seconds: number): void {
    const sb = this.sb;
    if (!sb || sb.buffered.length === 0) return;
    const lo = sb.buffered.start(0);
    const hi = sb.buffered.end(sb.buffered.length - 1);
    const target = Math.min(hi, Math.max(lo, this.audio.currentTime + seconds));
    this.audio.currentTime = target;
    this.ended = false;
    this.refresh(true);
  }

  setRate(rate: number): void {
    this.rate = clampRate(rate);
    this.audio.playbackRate = this.rate;
    this.audio.preservesPitch = true;
  }

  get currentRate(): number {
    return this.rate;
  }

  stop(): void {
    this.teardown();
    const wasIdle = this.status === "idle";
    this.status = "idle";
    if (!wasIdle) this.emit();
  }

  private teardown(): void {
    const ms = this.ms;
    if (ms) {
      try {
        if (this.sb && ms.readyState === "open") this.sb.abort();
      } catch {
        // ignore
      }
      try {
        if (ms.readyState === "open") ms.endOfStream();
      } catch {
        // ignore
      }
    }
    this.audio.pause();
    if (this.audio.getAttribute?.("src") || this.audio.src) {
      this.audio.removeAttribute?.("src");
      this.audio.load?.();
    }
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = null;
    this.ms = null;
    this.sb = null;
    this.queue = [];
    this.queueMeta = [];
    this.chunkStarts = [];
    this.appending = false;
    this.pending = [];
    this.done = false;
    this.ended = false;
    this.chunks = 0;
    this.errorMessage = undefined;
    this.startMs = undefined;
    this.timeline.clear();
  }

  private computeStatus(): OffscreenStatusName {
    if (this.status === "error") return "error";
    if (this.status === "idle") return "idle";
    if (this.ended || (this.done && this.audio.ended)) return "ended";
    if (!this.wantPlay || this.audio.paused) {
      if (!this.wantPlay) return "paused";
      if (this.chunks === 0) return "loading";
    }
    if (this.chunks === 0) return "loading";
    const bufEnd = this.bufferedEnd();
    if (!this.done && this.audio.currentTime >= bufEnd - 0.05 && this.wantPlay) return "buffering";
    return this.wantPlay ? "playing" : "paused";
  }

  private snapshot(): EngineStatus {
    const posMs = this.audio.currentTime * 1000;
    const active: ActiveLine | null = this.timeline.activeAt(posMs);
    const s: EngineStatus = {
      status: this.status,
      positionMs: posMs,
      bufferedMs: this.bufferedEnd() * 1000,
      activeLine: active,
      artPause: this.timeline.artPauseAt(posMs, this.rate, this.wantPlay && !this.audio.paused),
      chunksReceived: this.chunks,
      done: this.done,
    };
    if (this.errorMessage) s.errorMessage = this.errorMessage;
    return s;
  }

  private refresh(force: boolean): void {
    if (this.status !== "error" && this.status !== "idle") this.status = this.computeStatus();
    else if (this.status === "idle" && this.ms) this.status = this.computeStatus();
    const snap = this.snapshot();
    const key = snap.status;
    const now = Date.now();
    if (force || key !== this.lastKey) {
      if (key !== this.lastKey || now - this.lastEmit >= STATUS_INTERVAL_MS) {
        this.lastKey = key;
        this.lastEmit = now;
        this.onStatus(snap);
      }
      return;
    }
    if (now - this.lastEmit >= STATUS_INTERVAL_MS) {
      this.lastEmit = now;
      this.onStatus(snap);
    }
  }

  private emit(): void {
    this.lastKey = this.status;
    this.lastEmit = Date.now();
    this.onStatus(this.snapshot());
  }
}

export function clampRate(r: number): number {
  if (!Number.isFinite(r)) return 1;
  return Math.min(MAX_RATE, Math.max(MIN_RATE, r));
}
