import { chapterFromUrl } from "./shared/chapter";
import { collectPanelUrls } from "./content/panels";
import { mountPlayer } from "./content/mount";

chrome.runtime.onMessage.addListener((msg: { kind?: string }, _sender, sendResponse) => {
  if (msg.kind === "GET_PANELS") {
    sendResponse({ chapter: chapterFromUrl(location.href), urls: collectPanelUrls(document) });
  }
  return false;
});

if (chapterFromUrl(location.href)) mountPlayer();
