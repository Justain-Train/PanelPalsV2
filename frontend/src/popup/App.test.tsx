import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { act } from "preact/test-utils";
import { render } from "preact";
import { installChromeStub } from "../test/chromeStub";
import { initialPlayerState } from "../shared/protocol";
import { App } from "./App";

const chapter = { chapterId: "t1-e2", title: "Some Title", episode: 2 };
let c: ReturnType<typeof installChromeStub>;
let el: HTMLElement;

const flush = () => act(async () => { await new Promise((r) => setTimeout(r, 0)); });
async function mount() {
  c.runtime.sendMessage.mockImplementation(async (m: { kind: string }) => (m.kind === "PLAYER_GET_STATE" ? initialPlayerState : undefined));
  await act(async () => { render(<App />, el); });
  await flush();
}

beforeEach(() => {
  c = installChromeStub();
  el = document.createElement("div");
  document.body.append(el);
});
afterEach(() => { render(null, el); el.remove(); });

describe("Popup", () => {
  it("shows prompt on unsupported page", async () => {
    c.tabs.query.mockResolvedValue([{ id: 5 }]);
    c.tabs.sendMessage.mockRejectedValue(new Error("no receiver"));
    await mount();
    expect(el.textContent).toContain("Open a Webtoon episode");
  });

  it("shows detected chapter and Play carries tabId", async () => {
    c.tabs.query.mockResolvedValue([{ id: 5 }]);
    c.tabs.sendMessage.mockResolvedValue({ chapter, urls: [] });
    await mount();
    expect(el.textContent).toContain("Some Title");
    await act(async () => { (el.querySelector('button[aria-label="Play"]') as HTMLButtonElement).click(); });
    expect(c.runtime.sendMessage).toHaveBeenCalledWith({ kind: "PLAYER_PLAY", tabId: 5 });
  });

  it("speed selection sends SET_RATE", async () => {
    await mount();
    const sel = el.querySelector("select")!;
    await act(async () => { sel.value = "2"; sel.dispatchEvent(new Event("change", { bubbles: true })); });
    expect(c.runtime.sendMessage).toHaveBeenCalledWith({ kind: "PLAYER_SET_RATE", rate: 2 });
  });

  it("never shows saved API key", async () => {
    c.storage.local.data.apiKey = "secret-key";
    await mount();
    expect(el.innerHTML).not.toContain("secret-key");
    expect((el.querySelector('input[type="password"]') as HTMLInputElement).value).toBe("");
  });

  it("Auto-scroll toggle reflects default and saves followScroll", async () => {
    await mount();
    const box = el.querySelector('input[type="checkbox"]') as HTMLInputElement;
    expect(box.checked).toBe(true);
    await act(async () => { box.checked = false; box.dispatchEvent(new Event("change", { bubbles: true })); });
    await flush();
    expect(c.storage.local.data.followScroll).toBe(false);
  });

  it("Auto-scroll loads saved off state", async () => {
    c.storage.local.data.followScroll = false;
    await mount();
    expect((el.querySelector('input[type="checkbox"]') as HTMLInputElement).checked).toBe(false);
  });
});
