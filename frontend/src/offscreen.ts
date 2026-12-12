import { AudioEngine } from "./offscreen/engine";
import { startChapterStream } from "./offscreen/stream";
import type { OffscreenCommand, OffscreenStatusMessage } from "./shared/protocol";

export interface OffscreenDeps {
  engine: AudioEngine;
  startStream: typeof startChapterStream;
}

const COMMAND_KINDS = new Set([
  "OFFSCREEN_PLAY",
  "OFFSCREEN_PAUSE",
  "OFFSCREEN_RESUME",
  "OFFSCREEN_SEEK_BY",
  "OFFSCREEN_SET_RATE",
  "OFFSCREEN_STOP",
]);

export function isOffscreenCommand(m: unknown): m is OffscreenCommand {
  return typeof m === "object" && m !== null && COMMAND_KINDS.has((m as { kind?: unknown }).kind as string);
}

/** Commands come only from our own extension pages (the service worker), never content scripts. */
export function isTrustedSender(sender: chrome.runtime.MessageSender): boolean {
  return sender.id === chrome.runtime.id && !sender.tab;
}

export function createController(deps: OffscreenDeps) {
  const { engine, startStream } = deps;
  let abort: AbortController | null = null;
  let playId = 0;

  function stopStream(): void {
    abort?.abort();
    abort = null;
  }

  function handle(msg: unknown): boolean {
    if (!isOffscreenCommand(msg)) return false;
    switch (msg.kind) {
      case "OFFSCREEN_PLAY": {
        stopStream();
        engine.stop(); // its idle status still carries the previous playId
        playId = msg.playId;
        const ac = new AbortController();
        abort = ac;
        engine.start(msg.rate, msg.startMs);
        const opts = {
          baseUrl: msg.baseUrl,
          chapterId: msg.chapterId,
          imageUrls: msg.imageUrls,
          signal: ac.signal,
          onEvent: (e: Parameters<Parameters<typeof startStream>[0]["onEvent"]>[0]) => {
            if (ac.signal.aborted) return;
            if (e.type === "chunk") engine.addChunk(e);
            else if (e.type === "done") engine.markDone();
            else {
              stopStream();
              engine.fail(e.message);
            }
          },
          ...(msg.apiKey ? { apiKey: msg.apiKey } : {}),
        };
        startStream(opts).catch((err: unknown) => {
          if (ac.signal.aborted) return;
          stopStream();
          engine.fail(err instanceof Error ? err.message : "Streaming failed");
        });
        break;
      }
      case "OFFSCREEN_PAUSE":
        engine.pause();
        break;
      case "OFFSCREEN_RESUME":
        engine.play();
        break;
      case "OFFSCREEN_SEEK_BY":
        engine.seekBy(msg.seconds);
        break;
      case "OFFSCREEN_SET_RATE":
        engine.setRate(msg.rate);
        break;
      case "OFFSCREEN_STOP":
        stopStream();
        engine.stop();
        break;
    }
    return true;
  }

  return { handle, getPlayId: () => playId };
}

export function initOffscreen(): void {
  let ctl: ReturnType<typeof createController> | undefined;
  const engine = new AudioEngine((s) => {
    const m: OffscreenStatusMessage = { kind: "OFFSCREEN_STATUS", playId: ctl?.getPlayId() ?? 0, ...s };
    void chrome.runtime.sendMessage(m).catch(() => {});
  });
  ctl = createController({ engine, startStream: startChapterStream });
  chrome.runtime.onMessage.addListener((msg: unknown, sender: chrome.runtime.MessageSender) => {
    if (!isTrustedSender(sender)) return false;
    ctl?.handle(msg);
    return false;
  });
}

if (typeof chrome !== "undefined" && chrome.runtime?.onMessage && !import.meta.env?.VITEST) {
  initOffscreen();
}
