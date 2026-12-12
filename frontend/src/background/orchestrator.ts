import { chapterFromUrl } from "../shared/chapter";
import {
  initialPlayerState,
  type OffscreenCommand,
  type OffscreenStatusMessage,
  type PlayerCommand,
  type PlayerState,
  type PlayerStateMessage,
} from "../shared/protocol";
import { sanitizePanelUrls } from "../shared/panelUrls";
import { ensureOffscreenDocument, offscreenDocumentExists } from "./offscreenDoc";
import { createRetryGuard, TOO_MANY_RETRIES_ERROR } from "./retryGuard";
import { createProgressSaver, getStartMs } from "./progress";
import { BASE_URL_ERROR, getSettings, isBaseUrlAllowed, saveSettings } from "./settings";
import { reducer, type PlayerAction } from "./store";

export const STATE_KEY = "playerState";
export const PLAY_ID_KEY = "playId";
export const PANELS_ERROR = "Couldn't find this episode's panels";
export const UNSUPPORTED_PAGE_ERROR = "Open a Webtoon episode to listen";
export const PAUSED_NO_PLAYER_MESSAGE = "Paused – press play to continue";

const UI_KINDS = new Set([
  "PLAYER_PLAY",
  "PLAYER_PAUSE",
  "PLAYER_RESUME",
  "PLAYER_SEEK_BY",
  "PLAYER_SET_RATE",
  "PLAYER_STOP",
  "PLAYER_GET_STATE",
]);

function isPlayerCommand(m: unknown): m is PlayerCommand {
  return typeof m === "object" && m !== null && UI_KINDS.has((m as { kind?: unknown }).kind as string);
}

function isOffscreenStatus(m: unknown): m is OffscreenStatusMessage {
  return typeof m === "object" && m !== null && (m as { kind?: unknown }).kind === "OFFSCREEN_STATUS";
}

interface PanelsReply {
  chapter: { chapterId: string; title: string; episode: number } | null;
  urls: string[];
}

function isLive(status: PlayerState["status"]): boolean {
  return status === "loading" || status === "buffering" || status === "playing";
}

export function createOrchestrator() {
  let state: PlayerState = { ...initialPlayerState };
  const saver = createProgressSaver();
  const retry = createRetryGuard();
  let playId = 0;
  let playing = false; // in-flight guard: a play() is between click and OFFSCREEN_PLAY

  const ready: Promise<void> = (async () => {
    try {
      const r = (await chrome.storage.session.get([STATE_KEY, PLAY_ID_KEY])) as Record<string, unknown>;
      const saved = r[STATE_KEY];
      if (saved && typeof saved === "object") state = reducer(state, { type: "HYDRATE", state: saved as PlayerState });
      const id = r[PLAY_ID_KEY];
      if (typeof id === "number" && Number.isFinite(id)) playId = id;
      if (isLive(state.status) || state.status === "paused") {
        // Offscreen doc may have been closed (idle timeout / browser restart) while we were asleep
        if (!(await offscreenDocumentExists().catch(() => true))) {
          dispatch({ type: "PAUSED_NO_PLAYER", message: PAUSED_NO_PLAYER_MESSAGE });
        }
      }
    } catch (e) {
      console.error("PanelPals state rehydrate failed", e);
    }
  })();

  function broadcast(): void {
    const msg: PlayerStateMessage = { kind: "PLAYER_STATE", state };
    void chrome.runtime.sendMessage(msg).catch(() => {});
    if (state.tabId !== undefined) void chrome.tabs.sendMessage(state.tabId, msg).catch(() => {});
  }

  function dispatch(action: PlayerAction): void {
    state = reducer(state, action);
    void chrome.storage.session.set({ [STATE_KEY]: state }).catch(() => {});
    broadcast();
  }

  function toOffscreen(cmd: OffscreenCommand): void {
    void chrome.runtime.sendMessage(cmd).catch(() => {});
  }

  async function stop(): Promise<void> {
    const wasActive = state.status !== "idle" && state.status !== "error";
    if (wasActive) await saver.flush(state.chapter?.chapterId, state.positionMs).catch(() => {});
    toOffscreen({ kind: "OFFSCREEN_STOP" });
    saver.reset();
    dispatch({ type: "STOPPED" });
  }

  async function play(requestedTab?: number, forceRestart = false): Promise<void> {
    if (playing) return;
    playing = true;
    try {
      await playInner(requestedTab, forceRestart);
    } finally {
      playing = false;
    }
  }

  async function playInner(requestedTab?: number, forceRestart = false): Promise<void> {
    let tabId = requestedTab;
    if (tabId === undefined) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      tabId = tab?.id;
    }
    if (tabId === undefined) return dispatch({ type: "ERROR", message: UNSUPPORTED_PAGE_ERROR });

    const settings = await getSettings();
    if (!isBaseUrlAllowed(settings.baseUrl)) return dispatch({ type: "ERROR", message: BASE_URL_ERROR, tabId });

    let reply: PanelsReply | undefined;
    try {
      reply = (await chrome.tabs.sendMessage(tabId, { kind: "GET_PANELS" })) as PanelsReply | undefined;
    } catch {
      reply = undefined;
    }
    if (!reply?.chapter || !Array.isArray(reply.urls) || reply.urls.length === 0) {
      return dispatch({ type: "ERROR", message: UNSUPPORTED_PAGE_ERROR, tabId });
    }

    const chapter = reply.chapter;
    const urls = sanitizePanelUrls(reply.urls);
    if (urls.length === 0) return dispatch({ type: "ERROR", message: PANELS_ERROR, tabId });
    const sameChapter = state.chapter?.chapterId === chapter.chapterId;
    let restart = forceRestart && sameChapter;
    if (sameChapter && !restart && isLive(state.status) && !(await offscreenDocumentExists().catch(() => true))) {
      restart = true; // state says active but the player is gone
    }
    if (sameChapter && !restart && isLive(state.status)) return;
    // A restart of a paused chapter skips the error cooldown, but the starts-per-minute cap always applies
    const verdict = retry.check(chapter.chapterId);
    if (verdict === "cooldown" && !restart) return;
    if (verdict === "limit") return dispatch({ type: "ERROR", message: TOO_MANY_RETRIES_ERROR, tabId });
    retry.recordStart(chapter.chapterId);
    if (state.status !== "idle") toOffscreen({ kind: "OFFSCREEN_STOP" });
    saver.reset();
    playId += 1;
    void chrome.storage.session.set({ [PLAY_ID_KEY]: playId }).catch(() => {});
    dispatch({ type: "PLAY_REQUESTED", chapter, tabId, rate: settings.rate });
    try {
      await ensureOffscreenDocument();
    } catch (e) {
      console.error("PanelPals offscreen create failed", e);
      retry.recordError(chapter.chapterId);
      return dispatch({ type: "ERROR", message: "Could not start audio player", tabId });
    }
    const startMs = await getStartMs(chapter.chapterId);
    const cmd: OffscreenCommand = {
      kind: "OFFSCREEN_PLAY",
      playId,
      chapterId: chapter.chapterId,
      imageUrls: urls,
      baseUrl: settings.baseUrl,
      rate: settings.rate,
      ...(settings.apiKey ? { apiKey: settings.apiKey } : {}),
      ...(startMs !== undefined ? { startMs } : {}),
    };
    toOffscreen(cmd);
  }

  /** True when state claims an active session but the offscreen document no longer exists. */
  async function playerGone(): Promise<boolean> {
    if (!state.chapter || (state.status !== "paused" && !isLive(state.status))) return false;
    return !(await offscreenDocumentExists().catch(() => true));
  }

  async function handleCommand(cmd: PlayerCommand, senderTabId?: number): Promise<PlayerState | void> {
    await ready;
    switch (cmd.kind) {
      case "PLAYER_GET_STATE":
        return state;
      case "PLAYER_PLAY":
        return play(senderTabId ?? cmd.tabId, await playerGone());
      case "PLAYER_PAUSE":
        return toOffscreen({ kind: "OFFSCREEN_PAUSE" });
      case "PLAYER_RESUME":
        if (await playerGone()) return play(state.tabId, true);
        return toOffscreen({ kind: "OFFSCREEN_RESUME" });
      case "PLAYER_SEEK_BY":
        return toOffscreen({ kind: "OFFSCREEN_SEEK_BY", seconds: cmd.seconds });
      case "PLAYER_SET_RATE":
        if (!(cmd.rate > 0)) return;
        await saveSettings({ rate: cmd.rate });
        dispatch({ type: "SET_RATE", rate: cmd.rate });
        return toOffscreen({ kind: "OFFSCREEN_SET_RATE", rate: cmd.rate });
      case "PLAYER_STOP":
        return stop();
    }
  }

  async function handleStatus(msg: OffscreenStatusMessage): Promise<void> {
    await ready;
    if (msg.playId !== playId) return; // status from a superseded/stopped session
    if (state.status === "idle" || state.status === "error") return; // stale status after stop/error
    const chapterId = state.chapter?.chapterId;
    dispatch({ type: "OFFSCREEN_STATUS", msg });
    if (msg.status === "error" && chapterId) retry.recordError(chapterId);
    await saver.onStatus(state.chapter?.chapterId, msg.status, msg.positionMs).catch(() => {});
  }

  function onMessage(msg: unknown, sender: chrome.runtime.MessageSender, sendResponse: (r?: unknown) => void): boolean {
    if (sender.id !== chrome.runtime.id) return false;
    if (isOffscreenStatus(msg)) {
      if (!sender.tab) void handleStatus(msg);
      return false;
    }
    if (!isPlayerCommand(msg)) return false;
    handleCommand(msg, sender.tab?.id)
      .then((r) => sendResponse(r ?? state))
      .catch((e) => {
        console.error("PanelPals command failed", e);
        sendResponse(state);
      });
    return true; // async response
  }

  async function onTabClosed(tabId: number): Promise<void> {
    await ready;
    if (state.tabId === tabId && state.status !== "idle") await stop();
  }

  async function onTabUpdated(tabId: number, changeInfo: { url?: string }): Promise<void> {
    if (!changeInfo.url) return;
    await ready;
    if (state.tabId !== tabId || state.status === "idle") return;
    if (chapterFromUrl(changeInfo.url)?.chapterId !== state.chapter?.chapterId) await stop();
  }

  function init(): void {
    chrome.runtime.onMessage.addListener(onMessage);
    chrome.tabs.onRemoved.addListener((tabId) => void onTabClosed(tabId));
    chrome.tabs.onUpdated.addListener((tabId, info) => void onTabUpdated(tabId, info));
  }

  return { init, onMessage, onTabClosed, onTabUpdated, getState: () => state, ready };
}
