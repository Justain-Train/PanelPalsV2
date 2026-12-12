import { beforeEach, describe, expect, it } from "vitest";
import { installChromeStub } from "../test/chromeStub";
import { createProgressSaver, getStartMs } from "./progress";

let c: ReturnType<typeof installChromeStub>;
beforeEach(() => {
  c = installChromeStub();
});

describe("progress saver", () => {
  it("throttles playing saves to 5 s", async () => {
    let t = 1000;
    const s = createProgressSaver(() => t);
    await s.onStatus("a", "playing", 100);
    t += 2000;
    await s.onStatus("a", "playing", 2100);
    expect(c.storage.local.set).toHaveBeenCalledTimes(1);
    t += 3000;
    await s.onStatus("a", "playing", 5100);
    expect(c.storage.local.set).toHaveBeenCalledTimes(2);
    expect(await getStartMs("a")).toBe(5100);
  });
  it("saves immediately on pause, never on loading/buffering/idle", async () => {
    const s = createProgressSaver(() => 1);
    await s.onStatus("a", "loading", 0);
    await s.onStatus("a", "buffering", 50);
    await s.onStatus("a", "idle", 50);
    expect(c.storage.local.set).not.toHaveBeenCalled();
    await s.onStatus("a", "paused", 777);
    expect(await getStartMs("a")).toBe(777);
  });
  it("resets position when ended; flush saves", async () => {
    const s = createProgressSaver(() => 1);
    await s.flush("a", 900);
    expect(await getStartMs("a")).toBe(900);
    await s.onStatus("a", "ended", 5000);
    expect(await getStartMs("a")).toBeUndefined();
  });
});
