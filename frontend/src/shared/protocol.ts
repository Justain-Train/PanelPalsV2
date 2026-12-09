// NDJSON events from POST /process/chapter/stream.
export interface BBox { left: number; top: number; right: number; bottom: number }

export interface LineTiming {
  line_index: number;
  image_index: number;
  bbox: BBox | null;
  kind: string;
  start_ms: number;
  end_ms: number;
  art_pause_ms?: number;
}

export interface ChunkEvent {
  type: "chunk";
  index: number;
  audio_b64: string;
  duration_ms: number;
  lines: LineTiming[];
}

export interface DoneEvent {
  type: "done";
  chunk_count: number;
  duration_ms: number;
  bubble_count: number;
  missing_lines: number[];
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export type StreamEvent = ChunkEvent | DoneEvent | ErrorEvent;

export function isStreamEvent(v: unknown): v is StreamEvent {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  switch (o.type) {
    case "chunk":
      return typeof o.index === "number" && typeof o.audio_b64 === "string" &&
        typeof o.duration_ms === "number" && Array.isArray(o.lines);
    case "done":
      return typeof o.chunk_count === "number" && typeof o.duration_ms === "number";
    case "error":
      return typeof o.message === "string";
    default:
      return false;
  }
}

export type OffscreenStatusName = "idle" | "loading" | "buffering" | "playing" | "paused" | "ended" | "error";
export type PlayerStatus = OffscreenStatusName;

export interface ActiveLine {
  line_index: number;
  image_index: number;
  bbox: BBox | null;
}

/** Silence before `toLine` (art skipped); positionMs/rate let the UI extrapolate. */
export interface ArtPause {
  toLine: ActiveLine;
  startMs: number;
  endMs: number;
  positionMs: number;
  rate: number;
  playing: boolean;
}

export interface PlayerChapter {
  chapterId: string;
  title: string;
  episode: number;
}

export interface PlayerState {
  status: PlayerStatus;
  chapter: PlayerChapter | null;
  positionMs: number;
  bufferedMs: number;
  durationKnownMs?: number;
  rate: number;
  activeLine: ActiveLine | null;
  artPause?: ArtPause | null;
  chunksReceived: number;
  done: boolean;
  errorMessage?: string;
  tabId?: number;
}

export const initialPlayerState: PlayerState = {
  status: "idle",
  chapter: null,
  positionMs: 0,
  bufferedMs: 0,
  rate: 1,
  activeLine: null,
  chunksReceived: 0,
  done: false,
};

// UI (popup/content) -> background
export type PlayerCommand =
  | { kind: "PLAYER_PLAY"; tabId?: number }
  | { kind: "PLAYER_PAUSE" }
  | { kind: "PLAYER_RESUME" }
  | { kind: "PLAYER_SEEK_BY"; seconds: number }
  | { kind: "PLAYER_SET_RATE"; rate: number }
  | { kind: "PLAYER_STOP" }
  | { kind: "PLAYER_GET_STATE" };

// background -> popup (runtime) and playing tab (tabs.sendMessage)
export interface PlayerStateMessage {
  kind: "PLAYER_STATE";
  state: PlayerState;
}

// Content script query.
export interface GetPanelsMessage { kind: "GET_PANELS" }

// background -> offscreen
export type OffscreenCommand =
  | {
      kind: "OFFSCREEN_PLAY";
      playId: number;
      chapterId: string;
      imageUrls: string[];
      baseUrl: string;
      apiKey?: string;
      rate: number;
      startMs?: number;
    }
  | { kind: "OFFSCREEN_PAUSE" }
  | { kind: "OFFSCREEN_RESUME" }
  | { kind: "OFFSCREEN_SEEK_BY"; seconds: number }
  | { kind: "OFFSCREEN_SET_RATE"; rate: number }
  | { kind: "OFFSCREEN_STOP" };

// offscreen -> background
export interface OffscreenStatusMessage {
  kind: "OFFSCREEN_STATUS";
  /** Id of the play session that produced this status (statuses caused by STOP carry the old id). */
  playId: number;
  status: OffscreenStatusName;
  positionMs: number;
  bufferedMs: number;
  activeLine: ActiveLine | null;
  artPause?: ArtPause | null;
  chunksReceived: number;
  done: boolean;
  errorMessage?: string;
}
