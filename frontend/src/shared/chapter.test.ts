import { describe, expect, it } from "vitest";
import { chapterFromUrl } from "./chapter";

describe("chapterFromUrl", () => {
  it("parses a viewer url", () => {
    const r = chapterFromUrl("https://www.webtoons.com/en/fantasy/my-cool-series/ep-12/viewer?title_no=123&episode_no=12");
    expect(r).toEqual({ chapterId: "t123-e12", title: "My Cool Series", episode: 12 });
    expect(r!.chapterId).toMatch(/^[A-Za-z0-9_-]{1,64}$/);
  });
  it("rejects invalid urls", () => {
    expect(chapterFromUrl("not a url")).toBeNull();
    expect(chapterFromUrl("https://example.com/en/a/b/c/viewer?title_no=1&episode_no=2")).toBeNull();
    expect(chapterFromUrl("https://www.webtoons.com/en/a/b/c/viewer?title_no=1")).toBeNull();
    expect(chapterFromUrl("https://www.webtoons.com/en/a/b/c/viewer?title_no=x&episode_no=2")).toBeNull();
    expect(chapterFromUrl("https://www.webtoons.com/en/a/b/c/list?title_no=1&episode_no=2")).toBeNull();
  });
});
