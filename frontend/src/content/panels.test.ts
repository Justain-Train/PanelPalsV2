import { beforeEach, describe, expect, it } from "vitest";
import { collectPanelUrls } from "./panels";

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
