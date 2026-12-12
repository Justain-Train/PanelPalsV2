import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "preact/test-utils";
import { render } from "preact";
import { installChromeStub } from "../test/chromeStub";
import { initialPlayerState } from "../shared/protocol";
import type { PlayerState } from "../shared/protocol";
import { MINIMIZED_KEY, Player } from "./Player";
import { setFollowResume, setFollowUi } from "./followStore";

const URL_OK = "https://www.webtoons.com/en/fantasy/tower-of-god/ep-1/viewer?title_no=95&episode_no=3";
const chapter = { chapterId: "t95-e3", title: "Tower Of God", episode: 3 };
let c: ReturnType<typeof installChromeStub>;
let el: HTMLElement;

const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 0)); });
async function mount(state: PlayerState, url = URL_OK) {
  c.runtime.sendMessage.mockImplementation(async (m: { kind: string }) => (m.kind === "PLAYER_GET_STATE" ? state : undefined));
  await act(async () => { render(<Player url={url} />, el); });
  await flush();
}
const btn = (label: string) => el.querySelector(`button[aria-label="${label}"]`) as HTMLButtonElement | null;
// jsdom events are never trusted (isTrusted is unforgeable), so simulate real user input via the mock.
const trust = vi.hoisted(() => ({ forced: true }));
vi.mock("./trusted", async (orig) => {
  const actual = await orig<typeof import("./trusted")>();
  return { trusted: (e: Event) => (trust.forced ? true : actual.trusted(e)) };
});
const userEvent = (type: string): Event => new Event(type, { bubbles: true });
const sentKinds = () => c.runtime.sendMessage.mock.calls.map((x) => (x[0] as { kind: string }).kind);

beforeEach(() => {
  c = installChromeStub();
  el = document.createElement("div");
  document.body.append(el);
});
afterEach(() => { render(null, el); el.remove(); });

describe("Player", () => {
  it("renders nothing on unsupported pages", async () => {
    await mount(initialPlayerState, "https://www.webtoons.com/en/");
    expect(el.innerHTML).toBe("");
  });

  it("idle shows Play and title", async () => {
    await mount(initialPlayerState);
    expect(btn("Play")).not.toBeNull();
    expect(el.textContent).toContain("Tower Of God");
  });

  it("loading shows processing status", async () => {
    await mount({ ...initialPlayerState, status: "loading", chapter });
    expect(el.textContent).toContain("Processing chapter");
  });

  it("playing shows Pause and panel number", async () => {
    await mount({ ...initialPlayerState, status: "playing", chapter, activeLine: { line_index: 0, image_index: 4, bbox: null } });
    expect(btn("Pause")).not.toBeNull();
    expect(el.textContent).toContain("Panel 5");
  });

  it("error shows message and Retry sends PLAYER_PLAY", async () => {
    await mount({ ...initialPlayerState, status: "error", chapter, errorMessage: "Boom" });
    expect(el.textContent).toContain("Boom");
    const retry = [...el.querySelectorAll("button")].find((b) => b.textContent === "Retry")!;
    await act(async () => { retry.dispatchEvent(userEvent("click")); });
    expect(sentKinds()).toContain("PLAYER_PLAY");
  });

  it("ignores untrusted (script-synthesized) clicks", async () => {
    await mount(initialPlayerState);
    c.runtime.sendMessage.mockClear();
    trust.forced = false;
    try {
      await act(async () => { btn("Play")!.click(); btn("Play")!.click(); });
      expect(sentKinds()).not.toContain("PLAYER_PLAY");
    } finally {
      trust.forced = true;
    }
    await act(async () => { btn("Play")!.dispatchEvent(userEvent("click")); });
    expect(sentKinds()).toContain("PLAYER_PLAY");
  });

  it("minimize toggle persists", async () => {
    await mount(initialPlayerState);
    await act(async () => { btn("Minimize player")!.dispatchEvent(userEvent("click")); });
    expect(c.storage.local.data[MINIMIZED_KEY]).toBe(true);
    expect(btn("Expand player")).not.toBeNull();
  });

  it("restores minimized state from storage", async () => {
    c.storage.local.data[MINIMIZED_KEY] = true;
    await mount(initialPlayerState);
    expect(btn("Expand player")).not.toBeNull();
  });

  it("speed selection sends SET_RATE", async () => {
    await mount(initialPlayerState);
    const sel = el.querySelector("select")!;
    await act(async () => { sel.value = "1.5"; sel.dispatchEvent(userEvent("change")); });
    expect(c.runtime.sendMessage).toHaveBeenCalledWith({ kind: "PLAYER_SET_RATE", rate: 1.5 });
  });

  it("Resume follow shows only when enabled and paused; click resumes", async () => {
    const resume = vi.fn();
    setFollowResume(resume);
    const resumeBtn = () => [...el.querySelectorAll("button")].find((b) => b.textContent === "Resume follow");
    await mount(initialPlayerState);
    expect(resumeBtn()).toBeUndefined();
    await act(async () => { setFollowUi({ enabled: true, paused: true }); });
    expect(resumeBtn()).toBeDefined();
    await act(async () => { resumeBtn()!.dispatchEvent(userEvent("click")); });
    expect(resume).toHaveBeenCalledTimes(1);
    await act(async () => { setFollowUi({ enabled: false, paused: true }); });
    expect(resumeBtn()).toBeUndefined();
    await act(async () => { setFollowUi({ enabled: true, paused: false }); });
  });

  it("+10s resumes follow and seeks", async () => {
    const resume = vi.fn();
    setFollowResume(resume);
    await mount(initialPlayerState);
    await act(async () => { btn("Forward 10 seconds")!.dispatchEvent(userEvent("click")); });
    expect(resume).toHaveBeenCalledTimes(1);
    expect(c.runtime.sendMessage).toHaveBeenCalledWith({ kind: "PLAYER_SEEK_BY", seconds: 10 });
  });

  it("untrusted +10s does not resume", async () => {
    const resume = vi.fn();
    setFollowResume(resume);
    await mount(initialPlayerState);
    trust.forced = false;
    try {
      await act(async () => { btn("Forward 10 seconds")!.click(); });
    } finally {
      trust.forced = true;
    }
    expect(resume).not.toHaveBeenCalled();
  });
});
