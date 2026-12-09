import { beforeEach, describe, expect, it, vi } from "vitest";
import { installChromeStub } from "../test/chromeStub";
import { createOrchestrator } from "./orchestrator";
import { TOO_MANY_RETRIES_ERROR } from "./retryGuard";
import { saveProgress } from "./progress";
import { saveSettings } from "./settings";

const chapter = { chapterId: "t1-e2", title: "T", episode: 2 };
let c: ReturnType<typeof installChromeStub>;

function sent(kind: string) {
  return c.runtime.sendMessage.mock.calls.map((x) => x[0] as { kind: string }).filter((m) => m.kind === kind);
}
function send(o: ReturnType<typeof createOrchestrator>, msg: unknown, tab?: number) {
  return new Promise<unknown>((resolve) => {
    o.onMessage(msg, { id: c.runtime.id, tab: tab === undefined ? undefined : { id: tab } } as chrome.runtime.MessageSender, resolve);
  });
}

beforeEach(() => {
  c = installChromeStub();
  c.tabs.sendMessage.mockImplementation(async (_t: number, m: { kind: string }) =>
    m.kind === "GET_PANELS" ? { chapter, urls: ["https://webtoon-phinf.pstatic.net/1.jpg"] } : undefined,
  );
});

describe("orchestrator", () => {
  it("PLAY happy path sends OFFSCREEN_PLAY with startMs from saved progress", async () => {
    await saveProgress("t1-e2", 4200);
    await saveSettings({ apiKey: "k" });
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    const play = sent("OFFSCREEN_PLAY")[0];
    expect(play).toMatchObject({
      chapterId: "t1-e2",
      imageUrls: ["https://webtoon-phinf.pstatic.net/1.jpg"],
      baseUrl: "http://localhost:8000",
      apiKey: "k",
      rate: 1,
      startMs: 4200,
    });
    expect(o.getState()).toMatchObject({ status: "loading", tabId: 5, chapter });
    expect(c.storage.session.data.playerState).toMatchObject({ status: "loading" });
    expect(c.tabs.sendMessage).toHaveBeenCalledWith(5, expect.objectContaining({ kind: "PLAYER_STATE" }));
  });

  it("unsupported page yields an error state and no offscreen", async () => {
    c.tabs.sendMessage.mockResolvedValue({ chapter: null, urls: [] });
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(o.getState()).toMatchObject({ status: "error", errorMessage: "Open a Webtoon episode to listen" });
    expect(c.offscreen.createDocument).not.toHaveBeenCalled();
  });

  it("content script missing (sendMessage rejects) is also unsupported", async () => {
    c.tabs.sendMessage.mockRejectedValue(new Error("no receiver"));
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(o.getState().errorMessage).toBe("Open a Webtoon episode to listen");
  });

  it("disallowed backend URL errors", async () => {
    await saveSettings({ baseUrl: "https://evil.example.com" });
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(o.getState()).toMatchObject({ status: "error", errorMessage: "Backend URL not allowed" });
    expect(sent("OFFSCREEN_PLAY")).toHaveLength(0);
  });

  it("creates the offscreen document once under concurrent PLAYs", async () => {
    const o = createOrchestrator();
    await Promise.all([
      send(o, { kind: "PLAYER_PLAY", tabId: 5 }),
      send(o, { kind: "PLAYER_PLAY", tabId: 5 }),
      send(o, { kind: "PLAYER_PLAY", tabId: 5 }),
    ]);
    expect(c.offscreen.createDocument).toHaveBeenCalledTimes(1);
  });

  it("relays status and saves progress on pause", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    o.onMessage(
      { kind: "OFFSCREEN_STATUS", playId: 1, status: "paused", positionMs: 3000, bufferedMs: 9000, activeLine: null, chunksReceived: 1, done: false },
      { id: c.runtime.id } as chrome.runtime.MessageSender,
      vi.fn(),
    );
    await vi.waitFor(() => expect(c.storage.local.data.progress).toMatchObject({ "t1-e2": { positionMs: 3000 } }));
    expect(o.getState()).toMatchObject({ status: "paused", positionMs: 3000 });
  });

  it("duplicate PLAY for the same chapter yields one OFFSCREEN_PLAY", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(sent("OFFSCREEN_PLAY")).toHaveLength(1);
  });

  it("PLAY for a different chapter replaces the current one", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    c.tabs.sendMessage.mockImplementation(async (_t: number, m: { kind: string }) =>
      m.kind === "GET_PANELS" ? { chapter: { ...chapter, chapterId: "t1-e3" }, urls: ["https://webtoon-phinf.pstatic.net/2.jpg"] } : undefined,
    );
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(sent("OFFSCREEN_PLAY")).toHaveLength(2);
  });

  it("filters panel URLs and errors when none remain", async () => {
    c.tabs.sendMessage.mockImplementation(async (_t: number, m: { kind: string }) =>
      m.kind === "GET_PANELS" ? { chapter, urls: ["http://localhost/a.jpg", "https://evil.com/a.jpg"] } : undefined,
    );
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    expect(o.getState()).toMatchObject({ status: "error", errorMessage: "Couldn't find this episode's panels" });
    expect(sent("OFFSCREEN_PLAY")).toHaveLength(0);
  });

  it("rejects messages from other extension ids", () => {
    const o = createOrchestrator();
    const r = o.onMessage({ kind: "PLAYER_PLAY", tabId: 5 }, { id: "other" } as chrome.runtime.MessageSender, vi.fn());
    expect(r).toBe(false);
    expect(sent("OFFSCREEN_PLAY")).toHaveLength(0);
  });

  it("ignores OFFSCREEN_STATUS from a content script or foreign id", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    const st = { kind: "OFFSCREEN_STATUS", playId: 1, status: "paused", positionMs: 3000, bufferedMs: 9000, activeLine: null, chunksReceived: 1, done: false };
    o.onMessage(st, { id: c.runtime.id, tab: { id: 5 } } as chrome.runtime.MessageSender, vi.fn());
    o.onMessage(st, { id: "other" } as chrome.runtime.MessageSender, vi.fn());
    await new Promise((r) => setTimeout(r, 10));
    expect(o.getState().status).toBe("loading");
  });

  it("content-script PLAY uses sender.tab.id, ignoring cmd.tabId", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 99 }, 5);
    expect(o.getState().tabId).toBe(5);
    expect(c.tabs.sendMessage).toHaveBeenCalledWith(5, { kind: "GET_PANELS" });
  });

  it("closing the playing tab stops playback", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    c.runtime.sendMessage.mockClear();
    await o.onTabClosed(9);
    expect(sent("OFFSCREEN_STOP")).toHaveLength(0);
    await o.onTabClosed(5);
    expect(sent("OFFSCREEN_STOP")).toHaveLength(1);
    expect(o.getState().status).toBe("idle");
  });

  it("navigating the tab to another chapter stops; same chapter does not", async () => {
    const o = createOrchestrator();
    await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
    const url = (e: number) => `https://www.webtoons.com/en/romance/show/ep/viewer?title_no=1&episode_no=${e}`;
    await o.onTabUpdated(5, { url: url(2) });
    expect(o.getState().status).toBe("loading");
    await o.onTabUpdated(5, { url: url(3) });
    expect(o.getState().status).toBe("idle");
  });

  it("rehydrates state from storage.session", async () => {
    c.storage.session.data.playerState = { status: "paused", chapter, positionMs: 10, tabId: 5, rate: 1 };
    const o = createOrchestrator();
    await o.ready;
    expect(o.getState()).toMatchObject({ status: "paused", positionMs: 10 });
    expect(await send(o, { kind: "PLAYER_GET_STATE" })).toMatchObject({ status: "paused" });
  });

  describe("retry loop bug", () => {
    const st = (playId: number, status: string, extra: object = {}) => ({
      kind: "OFFSCREEN_STATUS", playId, status, positionMs: 0, bufferedMs: 0, activeLine: null, chunksReceived: 0, done: false, ...extra,
    });
    const fromOffscreen = (o: ReturnType<typeof createOrchestrator>, m: unknown) =>
      o.onMessage(m, { id: c.runtime.id } as chrome.runtime.MessageSender, vi.fn());
    const settle = () => new Promise((r) => setTimeout(r, 10));

    it("stale idle (old playId) after error -> PLAY does not clobber loading", async () => {
      vi.useFakeTimers({ toFake: ["Date"] });
      try {
        const o = createOrchestrator();
        await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
        fromOffscreen(o, st(1, "error", { errorMessage: "boom" }));
        await settle();
        expect(o.getState().status).toBe("error");
        vi.setSystemTime(Date.now() + 6000);
        await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
        expect(o.getState().status).toBe("loading");
        expect(sent("OFFSCREEN_PLAY").map((m) => (m as unknown as { playId: number }).playId)).toEqual([1, 2]);
        fromOffscreen(o, st(1, "idle")); // reply to the STOP, arrives after PLAY_REQUESTED
        await settle();
        expect(o.getState().status).toBe("loading");
        fromOffscreen(o, st(2, "playing", { chunksReceived: 1 }));
        await settle();
        expect(o.getState().status).toBe("playing");
      } finally {
        vi.useRealTimers();
      }
    });

    it("10 rapid PLAY clicks after an error send exactly one OFFSCREEN_PLAY", async () => {
      vi.useFakeTimers({ toFake: ["Date"] });
      try {
        const o = createOrchestrator();
        await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
        fromOffscreen(o, st(1, "error", { errorMessage: "boom" }));
        await settle();
        vi.setSystemTime(Date.now() + 6000);
        c.runtime.sendMessage.mockClear();
        const clicks = Array.from({ length: 10 }, () => send(o, { kind: "PLAYER_PLAY", tabId: 5 }));
        await Promise.all(clicks);
        fromOffscreen(o, st(1, "idle"));
        await settle();
        await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
        expect(sent("OFFSCREEN_PLAY")).toHaveLength(1);
        expect(o.getState().status).toBe("loading");
      } finally {
        vi.useRealTimers();
      }
    });

    it("PLAY inside the error cooldown is ignored", async () => {
      const o = createOrchestrator();
      await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      fromOffscreen(o, st(1, "error", { errorMessage: "boom" }));
      await settle();
      await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      expect(sent("OFFSCREEN_PLAY")).toHaveLength(1);
      expect(o.getState().status).toBe("error");
    });

    it("in-flight guard ignores PLAYs during a slow GET_PANELS", async () => {
      let release!: () => void;
      const gate = new Promise<void>((r) => { release = r; });
      c.tabs.sendMessage.mockImplementation(async (_t: number, m: { kind: string }) => {
        if (m.kind !== "GET_PANELS") return undefined;
        await gate;
        return { chapter, urls: ["https://webtoon-phinf.pstatic.net/1.jpg"] };
      });
      const o = createOrchestrator();
      const first = send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      const rest = [1, 2, 3].map(() => send(o, { kind: "PLAYER_PLAY", tabId: 5 }));
      await Promise.all(rest);
      release();
      await first;
      expect(c.tabs.sendMessage.mock.calls.filter((x) => (x[1] as { kind: string }).kind === "GET_PANELS")).toHaveLength(1);
      expect(sent("OFFSCREEN_PLAY")).toHaveLength(1);
    });

    it("caps starts per chapter per minute with a clear error", async () => {
      vi.useFakeTimers({ toFake: ["Date"] });
      try {
        const o = createOrchestrator();
        for (let i = 1; i <= 3; i++) {
          await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
          fromOffscreen(o, st(i, "error", { errorMessage: "boom" }));
          await settle();
          vi.setSystemTime(Date.now() + 6000);
        }
        await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
        expect(sent("OFFSCREEN_PLAY")).toHaveLength(3);
        expect(o.getState()).toMatchObject({ status: "error", errorMessage: "Too many retries — wait a minute and try again" });
      } finally {
        vi.useRealTimers();
      }
    });
  });

  describe("offscreen doc gone", () => {
    const paused = { status: "paused", chapter, positionMs: 4200, tabId: 5, rate: 1 };
    const docExists = (v: boolean) => c.offscreen.hasDocument.mockImplementation(async () => v);

    it("RESUME with doc missing restarts via OFFSCREEN_PLAY with saved startMs", async () => {
      await saveProgress("t1-e2", 4200);
      c.storage.session.data.playerState = paused;
      docExists(true);
      const o = createOrchestrator();
      await o.ready;
      docExists(false);
      await send(o, { kind: "PLAYER_RESUME" });
      expect(sent("OFFSCREEN_RESUME")).toHaveLength(0);
      expect(sent("OFFSCREEN_PLAY")[0]).toMatchObject({ chapterId: "t1-e2", startMs: 4200 });
    });

    it("RESUME with doc present sends OFFSCREEN_RESUME", async () => {
      c.storage.session.data.playerState = paused;
      docExists(true);
      const o = createOrchestrator();
      await send(o, { kind: "PLAYER_RESUME" });
      expect(sent("OFFSCREEN_RESUME")).toHaveLength(1);
      expect(sent("OFFSCREEN_PLAY")).toHaveLength(0);
    });

    it("PLAY same chapter while 'playing' but doc missing restarts", async () => {
      docExists(true);
      const o = createOrchestrator();
      await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      expect(sent("OFFSCREEN_PLAY")).toHaveLength(1);
      docExists(false);
      await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      expect(sent("OFFSCREEN_PLAY")).toHaveLength(2);
    });

    it("more than 3 restarts in a minute -> TOO_MANY_RETRIES_ERROR", async () => {
      docExists(true);
      const o = createOrchestrator();
      await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      docExists(false);
      for (let i = 0; i < 6; i++) await send(o, { kind: "PLAYER_PLAY", tabId: 5 });
      expect(o.getState()).toMatchObject({ status: "error", errorMessage: TOO_MANY_RETRIES_ERROR });
      expect(sent("OFFSCREEN_PLAY").length).toBeLessThanOrEqual(3);
    });

    it("rehydrate paused + no doc -> paused with message", async () => {
      c.storage.session.data.playerState = paused;
      docExists(false);
      const o = createOrchestrator();
      await o.ready;
      expect(o.getState()).toMatchObject({ status: "paused", errorMessage: "Paused – press play to continue" });
    });

    it("rehydrate + doc exists leaves state unchanged", async () => {
      c.storage.session.data.playerState = paused;
      docExists(true);
      const o = createOrchestrator();
      await o.ready;
      expect(o.getState().errorMessage).toBeUndefined();
      expect(o.getState()).toMatchObject({ status: "paused", positionMs: 4200 });
    });
  });
});
