import type { ActiveLine, ArtPause, LineTiming } from "../shared/protocol";

export interface GlobalLine {
  line_index: number;
  image_index: number;
  bbox: LineTiming["bbox"];
  kind: string;
  startMs: number;
  endMs: number;
  artPauseMs: number;
}

// Lines with global (whole-stream) times, kept sorted by start.
export class Timeline {
  private lines: GlobalLine[] = [];
  private knownEndMs = 0;

  addChunk(chunkStartMs: number, durationMs: number, lines: LineTiming[]): void {
    for (const l of lines) {
      this.lines.push({
        line_index: l.line_index,
        image_index: l.image_index,
        bbox: l.bbox,
        kind: l.kind,
        startMs: chunkStartMs + l.start_ms,
        endMs: chunkStartMs + l.end_ms,
        artPauseMs: l.art_pause_ms ?? 0,
      });
    }
    this.lines.sort((a, b) => a.startMs - b.startMs);
    this.knownEndMs = Math.max(this.knownEndMs, chunkStartMs + durationMs);
  }

  get durationMs(): number {
    return this.knownEndMs;
  }

  get size(): number {
    return this.lines.length;
  }

  // Line whose [start, end) contains ms; null in gaps / out of range.
  activeLineAt(ms: number): GlobalLine | null {
    let lo = 0;
    let hi = this.lines.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if ((this.lines[mid] as GlobalLine).startMs <= ms) {
        found = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (found < 0) return null;
    const l = this.lines[found] as GlobalLine;
    return ms < l.endMs ? l : null;
  }

  activeAt(ms: number): ActiveLine | null {
    const l = this.activeLineAt(ms);
    return l ? { line_index: l.line_index, image_index: l.image_index, bbox: l.bbox } : null;
  }

  // Art-pause gap containing ms (prev end <= ms < next line start), or null.
  artPauseAt(ms: number, rate: number, playing: boolean): ArtPause | null {
    let lo = 0;
    let hi = this.lines.length - 1;
    let next = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if ((this.lines[mid] as GlobalLine).startMs > ms) {
        next = mid;
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }
    if (next < 0) return null;
    const b = this.lines[next] as GlobalLine;
    if (b.artPauseMs <= 0) return null;
    const prev = next > 0 ? (this.lines[next - 1] as GlobalLine) : null;
    if (prev && ms < prev.endMs) return null;
    const startMs = prev ? prev.endMs : Math.max(0, b.startMs - b.artPauseMs);
    return {
      toLine: { line_index: b.line_index, image_index: b.image_index, bbox: b.bbox },
      startMs,
      endMs: b.startMs,
      positionMs: ms,
      rate,
      playing,
    };
  }

  // Highest image_index of any line that has started by ms; -1 if none.
  panelProgress(ms: number): number {
    let p = -1;
    for (const l of this.lines) {
      if (l.startMs > ms) break;
      if (l.image_index > p) p = l.image_index;
    }
    return p;
  }

  clear(): void {
    this.lines = [];
    this.knownEndMs = 0;
  }
}
