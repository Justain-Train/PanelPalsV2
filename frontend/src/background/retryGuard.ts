export const ERROR_COOLDOWN_MS = 5_000;
export const WINDOW_MS = 60_000;
export const MAX_STARTS_PER_WINDOW = 3;
export const TOO_MANY_RETRIES_ERROR = "Too many retries — wait a minute and try again";

export type RetryVerdict = "ok" | "cooldown" | "limit";

/** Pure retry throttle: per-chapter error cooldown plus a starts-per-minute cap. */
export function createRetryGuard(now: () => number = Date.now) {
  const lastError = new Map<string, number>();
  const starts = new Map<string, number[]>();

  function recent(chapterId: string, t: number): number[] {
    const list = (starts.get(chapterId) ?? []).filter((s) => t - s < WINDOW_MS);
    starts.set(chapterId, list);
    return list;
  }

  return {
    check(chapterId: string): RetryVerdict {
      const t = now();
      const e = lastError.get(chapterId);
      if (e !== undefined && t - e < ERROR_COOLDOWN_MS) return "cooldown";
      if (recent(chapterId, t).length >= MAX_STARTS_PER_WINDOW) return "limit";
      return "ok";
    },
    recordStart(chapterId: string): void {
      const t = now();
      recent(chapterId, t).push(t);
    },
    recordError(chapterId: string): void {
      lastError.set(chapterId, now());
    },
  };
}
