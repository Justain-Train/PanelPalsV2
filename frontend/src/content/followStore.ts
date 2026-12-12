import { useEffect, useState } from "preact/hooks";

/** Shared between content.ts (owns the follow controller) and the Player UI. */
export interface FollowUi {
  enabled: boolean;
  paused: boolean;
}

let ui: FollowUi = { enabled: true, paused: false };
let resumeFn: () => void = () => {};
const subs = new Set<() => void>();

export function setFollowUi(patch: Partial<FollowUi>): void {
  ui = { ...ui, ...patch };
  subs.forEach((f) => f());
}
export function setFollowResume(fn: () => void): void {
  resumeFn = fn;
}
export function resumeFollow(): void {
  resumeFn();
}
export function useFollowUi(): FollowUi {
  const [v, setV] = useState(ui);
  useEffect(() => {
    const f = () => setV(ui);
    subs.add(f);
    f();
    return () => void subs.delete(f);
  }, []);
  return v;
}
