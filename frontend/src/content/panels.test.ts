import { beforeEach, describe, expect, it } from "vitest";
import { collectPanelUrls, collectUploadedImages } from "./panels";

describe("collectPanelUrls", () => {
  beforeEach(() => {
    document.body.innerHTML = `<div id="_imageList">
      <img class="_images" data-url="https://img.example/a.jpg" src="https://img.example/placeholder.gif">
      <img class="_images" src="https://img.example/b.jpg">
      <img class="_images" data-url="https://img.example/a.jpg">
      <img class="_images">
      <img class="_images" data-url="/rel/c.jpg">
    </div>`;
  });
  it("is ordered, deduped, absolute, and skips empty", () => {
    const urls = collectPanelUrls(document);
    expect(urls).toHaveLength(3);
    expect(urls[0]).toBe("https://img.example/a.jpg");
    expect(urls[1]).toBe("https://img.example/b.jpg");
    expect(urls[2]).toMatch(/^https?:\/\/.+\/rel\/c\.jpg$/);
  });
});

describe("collectUploadedImages", () => {
  it("skips non-pstatic and duplicate imgs, matching sanitized url order", () => {
    document.body.innerHTML = `<div id="_imageList">
      <img class="_images" id="a" data-url="https://webtoon-phinf.pstatic.net/a.jpg">
      <img class="_images" id="x" data-url="https://evil.example/x.jpg">
      <img class="_images" id="dup" data-url="https://webtoon-phinf.pstatic.net/a.jpg">
      <img class="_images" id="h" data-url="http://webtoon-phinf.pstatic.net/h.jpg">
      <img class="_images" id="b" data-url="https://webtoon-phinf.pstatic.net/b.jpg">
    </div>`;
    expect(collectUploadedImages(document).map((i) => i.id)).toEqual(["a", "b"]);
    expect(collectUploadedImages(document)).toHaveLength(
      collectPanelUrls(document).filter((u) => u.startsWith("https://webtoon-phinf.pstatic.net")).length,
    );
  });
  it("returns empty when no panels", () => {
    document.body.innerHTML = "";
    expect(collectUploadedImages(document)).toEqual([]);
  });
});
