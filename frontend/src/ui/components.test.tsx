import { afterEach, describe, expect, it } from "vitest";
import { render } from "preact";
import { initialPlayerState } from "../shared/protocol";
import { StatusLine } from "./components";

const chapter = { chapterId: "t1-e2", title: "T", episode: 2 };
const el = document.createElement("div");
afterEach(() => render(null, el));

describe("StatusLine", () => {
  it("shows errorMessage when paused", () => {
    render(<StatusLine state={{ ...initialPlayerState, status: "paused", chapter, errorMessage: "Paused – press play to continue" }} onRetry={() => undefined} />, el);
    expect(el.textContent).toBe("Paused – press play to continue");
  });
  it("renders nothing when paused without message", () => {
    render(<StatusLine state={{ ...initialPlayerState, status: "paused", chapter }} onRetry={() => undefined} />, el);
    expect(el.textContent).toBe("");
  });
});
