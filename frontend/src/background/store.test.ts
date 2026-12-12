import { describe, expect, it } from "vitest";
import { initialPlayerState, type OffscreenStatusMessage } from "../shared/protocol";
import { reducer } from "./store";

const chapter = { chapterId: "t1-e2", title: "T", episode: 2 };
const status = (o: Partial<OffscreenStatusMessage>): OffscreenStatusMessage => ({
  kind: "OFFSCREEN_STATUS",
  playId: 1,
  status: "playing",
  positionMs: 100,
  bufferedMs: 900,
  activeLine: null,
  chunksReceived: 2,
  done: false,
  ...o,
});

describe("reducer", () => {
  it("PLAY_REQUESTED resets to loading for the chapter", () => {
    const s = reducer(initialPlayerState, { type: "PLAY_REQUESTED", chapter, tabId: 7, rate: 1.5 });
    expect(s).toMatchObject({ status: "loading", chapter, tabId: 7, rate: 1.5, positionMs: 0 });
  });
  it("applies offscreen status and durationKnownMs when done", () => {
    let s = reducer(initialPlayerState, { type: "PLAY_REQUESTED", chapter, tabId: 7, rate: 1 });
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({}) });
    expect(s).toMatchObject({ status: "playing", positionMs: 100, bufferedMs: 900, chunksReceived: 2 });
    expect(s.durationKnownMs).toBeUndefined();
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({ done: true }) });
    expect(s.durationKnownMs).toBe(900);
  });
  it("captures and clears errorMessage", () => {
    let s = reducer(initialPlayerState, { type: "OFFSCREEN_STATUS", msg: status({ status: "error", errorMessage: "boom" }) });
    expect(s.errorMessage).toBe("boom");
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({}) });
    expect(s.errorMessage).toBeUndefined();
  });
  it("PAUSED_NO_PLAYER sets paused + message; next OFFSCREEN_STATUS clears it", () => {
    let s = reducer(initialPlayerState, { type: "PLAY_REQUESTED", chapter, tabId: 7, rate: 1 });
    s = reducer(s, { type: "PAUSED_NO_PLAYER", message: "Paused – press play to continue" });
    expect(s).toMatchObject({ status: "paused", errorMessage: "Paused – press play to continue", chapter });
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({ status: "loading" }) });
    expect(s.errorMessage).toBeUndefined();
  });
  it("ERROR and STOPPED keep the rate", () => {
    const s0 = reducer(initialPlayerState, { type: "SET_RATE", rate: 2 });
    const e = reducer(s0, { type: "ERROR", message: "x", tabId: 3 });
    expect(e).toMatchObject({ status: "error", errorMessage: "x", rate: 2, tabId: 3 });
    expect(reducer(e, { type: "STOPPED" })).toEqual({ ...initialPlayerState, rate: 2 });
  });
  it("passes artPause through and defaults to null", () => {
    const ap = { toLine: { line_index: 1, image_index: 0, bbox: null }, startMs: 0, endMs: 10, positionMs: 5, rate: 1, playing: true };
    let s = reducer(initialPlayerState, { type: "PLAY_REQUESTED", chapter, tabId: 7, rate: 1 });
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({ artPause: ap }) });
    expect(s.artPause).toEqual(ap);
    s = reducer(s, { type: "OFFSCREEN_STATUS", msg: status({}) });
    expect(s.artPause).toBeNull();
  });
});
