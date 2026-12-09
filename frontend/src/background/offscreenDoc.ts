export const OFFSCREEN_URL = "src/offscreen.html";

let inFlight: Promise<void> | null = null;

export async function offscreenDocumentExists(): Promise<boolean> {
  if (typeof chrome.offscreen?.hasDocument === "function") return chrome.offscreen.hasDocument();
  const ctxs = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT" as chrome.runtime.ContextType] });
  return ctxs.length > 0;
}

/** Ensure exactly one offscreen document exists; concurrent callers share one promise. */
export function ensureOffscreenDocument(): Promise<void> {
  if (!inFlight) {
    inFlight = (async () => {
      if (await offscreenDocumentExists()) return;
      await chrome.offscreen.createDocument({
        url: OFFSCREEN_URL,
        reasons: ["AUDIO_PLAYBACK" as chrome.offscreen.Reason],
        justification: "Play narrated Webtoon audio while the popup is closed",
      });
    })().finally(() => {
      inFlight = null;
    });
  }
  return inFlight;
}
