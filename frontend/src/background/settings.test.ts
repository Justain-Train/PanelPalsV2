import { beforeEach, describe, expect, it } from "vitest";
import { installChromeStub } from "../test/chromeStub";
import { getSettings, isBaseUrlAllowed, saveSettings } from "./settings";

beforeEach(() => {
  installChromeStub();
});

describe("settings", () => {
  it("returns defaults", async () => {
    expect(await getSettings()).toEqual({ baseUrl: "http://localhost:8000", rate: 1, followScroll: true });
  });
  it("round-trips values", async () => {
    await saveSettings({ baseUrl: "https://www.webtoons.com", apiKey: "k", rate: 1.25, followScroll: true });
    expect(await getSettings()).toEqual({ baseUrl: "https://www.webtoons.com", apiKey: "k", rate: 1.25, followScroll: true });
  });
  it("validates baseUrl against host_permissions", () => {
    expect(isBaseUrlAllowed("http://localhost:8000")).toBe(true);
    expect(isBaseUrlAllowed("http://localhost:8000/")).toBe(true);
    expect(isBaseUrlAllowed("http://localhost:9000")).toBe(false);
    expect(isBaseUrlAllowed("https://evil.example.com")).toBe(false);
    expect(isBaseUrlAllowed("ftp://localhost:8000")).toBe(false);
    expect(isBaseUrlAllowed("not a url")).toBe(false);
    expect(isBaseUrlAllowed("https://a.pstatic.net")).toBe(true);
    expect(isBaseUrlAllowed("https://pstatic.net.evil.com")).toBe(false);
  });
});
