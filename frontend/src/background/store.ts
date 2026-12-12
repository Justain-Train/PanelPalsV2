import {
  initialPlayerState,
  type OffscreenStatusMessage,
  type PlayerChapter,
  type PlayerState,
} from "../shared/protocol";

export type PlayerAction =
  | { type: "HYDRATE"; state: PlayerState }
  | { type: "PLAY_REQUESTED"; chapter: PlayerChapter; tabId: number; rate: number }
  | { type: "OFFSCREEN_STATUS"; msg: OffscreenStatusMessage }
  | { type: "SET_RATE"; rate: number }
  | { type: "ERROR"; message: string; tabId?: number }
  | { type: "PAUSED_NO_PLAYER"; message: string }
  | { type: "STOPPED" };

export function reducer(state: PlayerState, action: PlayerAction): PlayerState {
  switch (action.type) {
    case "HYDRATE":
      return { ...initialPlayerState, ...action.state };
    case "PLAY_REQUESTED":
      return {
        ...initialPlayerState,
        status: "loading",
        chapter: action.chapter,
        tabId: action.tabId,
        rate: action.rate,
      };
    case "OFFSCREEN_STATUS": {
      const m = action.msg;
      const next: PlayerState = {
        ...state,
        status: m.status,
        positionMs: m.positionMs,
        bufferedMs: m.bufferedMs,
        activeLine: m.activeLine,
        artPause: m.artPause ?? null,
        chunksReceived: m.chunksReceived,
        done: m.done,
      };
      if (m.done) next.durationKnownMs = m.bufferedMs;
      if (m.status === "error") next.errorMessage = m.errorMessage ?? "Playback error";
      else delete next.errorMessage;
      return next;
    }
    case "SET_RATE":
      return { ...state, rate: action.rate };
    case "ERROR":
      return {
        ...initialPlayerState,
        rate: state.rate,
        status: "error",
        errorMessage: action.message,
        ...(action.tabId !== undefined ? { tabId: action.tabId } : {}),
      };
    case "PAUSED_NO_PLAYER": {
      const next: PlayerState = { ...state, status: "paused", errorMessage: action.message };
      return next;
    }
    case "STOPPED":
      return { ...initialPlayerState, rate: state.rate };
  }
}
