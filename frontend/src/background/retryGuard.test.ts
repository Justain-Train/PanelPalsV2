import { describe, expect, it } from "vitest";
import { createRetryGuard } from "./retryGuard";

describe("retryGuard", () => {
  it("blocks the same chapter for 5s after an error, then allows", () => {
    let t = 1000;
    const g = createRetryGuard(() => t);
    expect(g.check("a")).toBe("ok");
    g.recordError("a");
    t += 4999;
    expect(g.check("a")).toBe("cooldown");
    expect(g.check("b")).toBe("ok");
    t += 1;
    expect(g.check("a")).toBe("ok");
  });

  it("allows 3 starts per 60s per chapter, then limits until the window slides", () => {
    let t = 0;
    const g = createRetryGuard(() => t);
    for (let i = 0; i < 3; i++) {
      expect(g.check("a")).toBe("ok");
      g.recordStart("a");
      t += 10_000;
    }
    expect(g.check("a")).toBe("limit");
    expect(g.check("b")).toBe("ok");
    t = 60_000;
    expect(g.check("a")).toBe("ok");
  });
});
