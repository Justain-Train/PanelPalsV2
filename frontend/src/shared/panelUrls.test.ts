import { describe, expect, it } from "vitest";
import { MAX_PANELS, sanitizePanelUrls } from "./panelUrls";

const ok = "https://webtoon-phinf.pstatic.net/a.jpg";

describe("sanitizePanelUrls", () => {
  it("keeps pstatic.net and subdomains over https", () => {
    expect(sanitizePanelUrls([ok, "https://pstatic.net/b.jpg"])).toEqual([ok, "https://pstatic.net/b.jpg"]);
  });
  it("drops non-pstatic, http, localhost, lookalikes, and invalid", () => {
    expect(
      sanitizePanelUrls([
        "https://evil.com/a.jpg",
        "http://webtoon-phinf.pstatic.net/a.jpg",
        "http://localhost:8000/a.jpg",
        "https://evilpstatic.net/a.jpg",
        "https://pstatic.net.evil.com/a.jpg",
        "not a url",
        42,
      ]),
    ).toEqual([]);
  });
  it("dedupes preserving order", () => {
    const b = "https://webtoon-phinf.pstatic.net/b.jpg";
    expect(sanitizePanelUrls([ok, b, ok])).toEqual([ok, b]);
  });
  it("caps at 200", () => {
    const many = Array.from({ length: 250 }, (_, i) => `https://webtoon-phinf.pstatic.net/${i}.jpg`);
    expect(sanitizePanelUrls(many)).toHaveLength(MAX_PANELS);
  });
  it("returns [] for non-arrays", () => {
    expect(sanitizePanelUrls(undefined)).toEqual([]);
  });
});
