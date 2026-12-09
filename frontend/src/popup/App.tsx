import { useEffect, useState } from "preact/hooks";
import type { ChapterInfo } from "../shared/chapter";
import { getSettings, isBaseUrlAllowed, saveSettings, BASE_URL_ERROR } from "../background/settings";
import { primaryAction } from "../ui/actions";
import { IconButton, ProgressBar, SpeedSelector, StatusLine } from "../ui/components";
import { PauseIcon, PlayIcon } from "../ui/icons";
import { sendCommand, usePlayerState } from "../ui/usePlayerState";

async function detectChapter(): Promise<{ chapter: ChapterInfo | null; tabId?: number }> {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.id === undefined) return { chapter: null };
    const reply = (await chrome.tabs.sendMessage(tab.id, { kind: "GET_PANELS" })) as
      | { chapter?: ChapterInfo | null }
      | undefined;
    return { chapter: reply?.chapter ?? null, tabId: tab.id };
  } catch {
    return { chapter: null };
  }
}

function Connection() {
  const [baseUrl, setBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [hasKey, setHasKey] = useState(false);
  const [msg, setMsg] = useState("");

  useEffect(() => {
    void getSettings().then((s) => {
      setBaseUrl(s.baseUrl);
      setHasKey(Boolean(s.apiKey));
    });
  }, []);

  const save = async (e: Event) => {
    e.preventDefault();
    if (!isBaseUrlAllowed(baseUrl)) return setMsg(BASE_URL_ERROR);
    const patch: { baseUrl: string; apiKey?: string } = { baseUrl };
    if (apiKey) patch.apiKey = apiKey;
    await saveSettings(patch);
    if (apiKey) setHasKey(true);
    setApiKey("");
    setMsg("Saved");
  };

  return (
    <details>
      <summary>Connection</summary>
      <form class="pp-card" style={{ boxShadow: "none", width: "auto", marginTop: "8px" }} onSubmit={save}>
        <label class="pp-label">Backend URL
          <input class="pp-input" type="url" value={baseUrl} onInput={(e) => setBaseUrl((e.currentTarget as HTMLInputElement).value)} />
        </label>
        <label class="pp-label">API key
          <input
            class="pp-input"
            type="password"
            autocomplete="off"
            value={apiKey}
            placeholder={hasKey ? "Saved (leave blank to keep)" : "Optional"}
            onInput={(e) => setApiKey((e.currentTarget as HTMLInputElement).value)}
          />
        </label>
        <div class="pp-row between">
          <button type="submit" class="pp-text-btn">Save</button>
          <span class="pp-sub" role="status">{msg}</span>
        </div>
      </form>
    </details>
  );
}

function AutoScroll() {
  const [on, setOn] = useState(true);
  useEffect(() => {
    void getSettings().then((s) => setOn(s.followScroll));
  }, []);
  return (
    <label class="pp-row between">
      <span class="pp-sub">Auto-scroll</span>
      <input
        type="checkbox"
        checked={on}
        onChange={(e) => {
          const v = (e.currentTarget as HTMLInputElement).checked;
          setOn(v);
          void saveSettings({ followScroll: v });
        }}
      />
    </label>
  );
}

export function App() {
  const state = usePlayerState();
  const [detected, setDetected] = useState<{ chapter: ChapterInfo | null; tabId?: number } | null>(null);
  useEffect(() => {
    void detectChapter().then(setDetected);
  }, []);

  const chapter = detected?.chapter ?? null;
  const showingState = state.status !== "idle" && state.chapter ? state : null;
  const shown = showingState?.chapter ?? chapter;
  const action = primaryAction(state);
  const command = action.command.kind === "PLAYER_PLAY" ? { ...action.command, tabId: detected?.tabId } : action.command;

  return (
    <div class="pp-root" style={{ width: "360px", padding: "16px", background: "var(--pp-bg)" }}>
      <div class="pp-card" style={{ boxShadow: "none", width: "auto", border: 0, padding: 0 }}>
        <h1 class="pp-wordmark">Panel<span>Pals</span></h1>
        {shown ? (
          <div>
            <h2 class="pp-title">{shown.title}</h2>
            <div class="pp-sub">
              Episode {shown.episode}
              {state.activeLine ? ` · Panel ${state.activeLine.image_index + 1}` : ""}
            </div>
          </div>
        ) : (
          <div class="pp-sub">Open a Webtoon episode</div>
        )}
        <div class="pp-row center">
          <IconButton
            label={action.label}
            primary
            large
            busy={action.busy}
            disabled={action.disabled || (!shown && state.status === "idle")}
            onClick={() => void sendCommand(command)}
          >
            {action.playing ? <PauseIcon /> : <PlayIcon />}
          </IconButton>
        </div>
        <ProgressBar positionMs={state.positionMs} bufferedMs={state.bufferedMs} durationKnownMs={state.durationKnownMs} />
        <StatusLine state={state} onRetry={() => void sendCommand({ kind: "PLAYER_PLAY", tabId: detected?.tabId })} />
        <div class="pp-row between">
          <span class="pp-sub">Speed</span>
          <SpeedSelector rate={state.rate} onChange={(rate) => void sendCommand({ kind: "PLAYER_SET_RATE", rate })} />
        </div>
        <AutoScroll />
        <Connection />
      </div>
    </div>
  );
}
