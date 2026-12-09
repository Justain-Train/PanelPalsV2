import type { OffscreenStatusName } from "../shared/protocol";

export const PROGRESS_KEY = "progress";
export const SAVE_INTERVAL_MS = 5000;

export interface SavedProgress {
  positionMs: number;
  updatedAt: number;
}

type ProgressMap = Record<string, SavedProgress>;

async function readAll(): Promise<ProgressMap> {
  const r = (await chrome.storage.local.get(PROGRESS_KEY)) as Record<string, unknown>;
  const v = r[PROGRESS_KEY];
  return typeof v === "object" && v !== null ? (v as ProgressMap) : {};
}

export async function saveProgress(chapterId: string, positionMs: number, now = Date.now()): Promise<void> {
  const all = await readAll();
  all[chapterId] = { positionMs: Math.max(0, Math.floor(positionMs)), updatedAt: now };
  await chrome.storage.local.set({ [PROGRESS_KEY]: all });
}

export async function getStartMs(chapterId: string): Promise<number | undefined> {
  const p = (await readAll())[chapterId];
  return p && p.positionMs > 0 ? p.positionMs : undefined;
}

/** Throttled saver: writes at most every 5 s while playing; immediately on pause/ended/flush. */
export function createProgressSaver(now: () => number = Date.now) {
  let lastSave = -Infinity;
  return {
    async onStatus(chapterId: string | undefined, status: OffscreenStatusName, positionMs: number): Promise<void> {
      if (!chapterId) return;
      const t = now();
      if (status === "playing") {
        if (t - lastSave < SAVE_INTERVAL_MS) return;
      } else if (status === "ended") {
        positionMs = 0; // finished: next listen starts over
      } else if (status !== "paused") {
        return; // never save on idle/loading/buffering/error
      }
      lastSave = t;
      await saveProgress(chapterId, positionMs, t);
    },
    async flush(chapterId: string | undefined, positionMs: number): Promise<void> {
      if (!chapterId) return;
      lastSave = now();
      await saveProgress(chapterId, positionMs, lastSave);
    },
    reset(): void {
      lastSave = -Infinity;
    },
  };
}
