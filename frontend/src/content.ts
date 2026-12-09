import { chapterFromUrl } from "./shared/chapter";
import { collectPanelUrls, collectUploadedImages } from "./content/panels";
import { createFollowController } from "./content/follow";
import { resumeFollow, setFollowResume, setFollowUi } from "./content/followStore";
import type { PlayerStateMessage, PlayerStatus } from "./shared/protocol";
import { mountPlayer } from "./content/mount";

chrome.runtime.onMessage.addListener((msg: { kind?: string }, _sender, sendResponse) => {
  if (msg.kind === "GET_PANELS") {
    sendResponse({ chapter: chapterFromUrl(location.href), urls: collectPanelUrls(document) });
  }
  return false;
});

const follow = createFollowController({
  getImages: () => collectUploadedImages(document),
  onPausedChange: (paused) => setFollowUi({ paused }),
});
setFollowResume(() => follow.resume());

const applyEnabled = (v: unknown) => {
  const enabled = v !== false;
  follow.setEnabled(enabled);
  setFollowUi({ enabled });
};
void chrome.storage.local.get("followScroll").then((r) => applyEnabled(r.followScroll));
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes.followScroll) applyEnabled(changes.followScroll.newValue);
});

if (chapterFromUrl(location.href)) mountPlayer();

const IDLE: PlayerStatus[] = ["idle", "ended", "error"];
let prevStatus: PlayerStatus = "idle";
chrome.runtime.onMessage.addListener((msg: { kind?: string }) => {
  if (msg.kind === "PLAYER_STATE") {
    const { state } = msg as PlayerStateMessage;
    if (IDLE.includes(prevStatus) && !IDLE.includes(state.status)) resumeFollow();
    prevStatus = state.status;
    follow.onArtPause(state.status === "playing" ? (state.artPause ?? null) : null);
    if (state.status === "playing") follow.onActiveLine(state.activeLine);
  }
  return false;
});
