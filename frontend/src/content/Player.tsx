import { useEffect, useState } from "preact/hooks";
import { chapterFromUrl } from "../shared/chapter";
import type { PlayerState } from "../shared/protocol";
import { initialPlayerState } from "../shared/protocol";
import { primaryAction } from "../ui/actions";
import { IconButton, ProgressBar, SpeedSelector, StatusLine } from "../ui/components";
import { Back10Icon, ExpandIcon, Fwd10Icon, MinimizeIcon, PauseIcon, PlayIcon } from "../ui/icons";
import { trusted } from "./trusted";
import { resumeFollow, useFollowUi } from "./followStore";
import { sendCommand, usePlayerState } from "../ui/usePlayerState";

export const MINIMIZED_KEY = "playerMinimized";


export function Player(props: { url?: string }) {
  const pageChapter = chapterFromUrl(props.url ?? location.href);
  const raw = usePlayerState();
  const [minimized, setMinimized] = useState(false);
  const follow = useFollowUi();

  useEffect(() => {
    void chrome.storage.local.get(MINIMIZED_KEY).then((r) => setMinimized(r[MINIMIZED_KEY] === true));
  }, []);

  if (!pageChapter) return null;

  // State for a different chapter is shown as idle for this page.
  const other = raw.chapter !== null && raw.chapter.chapterId !== pageChapter.chapterId;
  const state: PlayerState = other ? { ...initialPlayerState, rate: raw.rate } : raw;
  const chapter = state.chapter ?? pageChapter;
  const action = primaryAction(state);

  const toggleMin = (e: Event) => {
    if (!trusted(e)) return;
    const next = !minimized;
    setMinimized(next);
    void chrome.storage.local.set({ [MINIMIZED_KEY]: next });
  };
  const run = (e: Event) => { if (trusted(e)) void sendCommand(action.command); };
  const retry = (e: Event) => { if (trusted(e)) void sendCommand({ kind: "PLAYER_PLAY" }); };
  const playBtn = (
    <IconButton label={action.label} primary disabled={action.disabled} busy={action.busy} onClick={run}>
      {action.playing ? <PauseIcon /> : <PlayIcon />}
    </IconButton>
  );

  if (minimized) {
    return (
      <div class="pp-root pp-pill" role="region" aria-label="PanelPals player (minimized)">
        {playBtn}
        <div class="pp-grow">
          <div class="pp-sub" style={{ fontWeight: 600 }}>{chapter.title}</div>
          <ProgressBar positionMs={state.positionMs} bufferedMs={state.bufferedMs} durationKnownMs={state.durationKnownMs} />
        </div>
        <IconButton label="Expand player" onClick={toggleMin}><ExpandIcon /></IconButton>
      </div>
    );
  }

  return (
    <div class="pp-root pp-card" role="region" aria-label="PanelPals player">
      <div class="pp-row between">
        <div class="pp-grow">
          <h2 class="pp-title">{chapter.title}</h2>
          <div class="pp-sub">
            Episode {chapter.episode}
            {state.activeLine ? ` · Panel ${state.activeLine.image_index + 1}` : ""}
          </div>
        </div>
        <IconButton label="Minimize player" onClick={toggleMin}><MinimizeIcon /></IconButton>
      </div>
      <ProgressBar positionMs={state.positionMs} bufferedMs={state.bufferedMs} durationKnownMs={state.durationKnownMs} />
      <div class="pp-row center">
        <IconButton label="Back 10 seconds" onClick={(e) => { if (trusted(e)) void sendCommand({ kind: "PLAYER_SEEK_BY", seconds: -10 }); }}><Back10Icon /></IconButton>
        {playBtn}
        <IconButton label="Forward 10 seconds" onClick={(e) => { if (trusted(e)) resumeFollow(); void sendCommand({ kind: "PLAYER_SEEK_BY", seconds: 10 }); }}><Fwd10Icon /></IconButton>
      </div>
      <div class="pp-row between">
        {follow.enabled && follow.paused ? (
          <button type="button" class="pp-text-btn" onClick={(e) => { if (trusted(e)) resumeFollow(); }}>Resume follow</button>
        ) : null}
        <SpeedSelector rate={state.rate} onChange={(rate, e) => { if (trusted(e)) void sendCommand({ kind: "PLAYER_SET_RATE", rate }); }} />
      </div>
      <StatusLine state={state} onRetry={retry} />
    </div>
  );
}
