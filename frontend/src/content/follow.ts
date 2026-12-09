import type { ActiveLine, ArtPause, BBox } from "../shared/protocol";
import { trusted } from "./trusted";

/** Id of the player host element; keys pressed inside it never pause follow. */
export const PLAYER_HOST_ID = "panelpals-player-host";
const LOW = 0.15;
const HIGH = 0.75;
const TARGET = 1 / 3;
const NAV_KEYS = new Set(["PageUp", "PageDown", "ArrowUp", "ArrowDown", "Home", "End", " ", "Spacebar"]);

/** Absolute scrollY that places the line ~1/3 from viewport top, or null if already well in view. */
export function targetScrollY(
  img: Pick<HTMLImageElement, "clientWidth" | "naturalWidth" | "getBoundingClientRect">,
  bbox: BBox | null,
  viewportH: number,
  scrollY: number,
  force = false,
): number | null {
  const rect = img.getBoundingClientRect();
  const scale = img.naturalWidth > 0 ? img.clientWidth / img.naturalWidth : 0;
  const offset = bbox && scale > 0 ? ((bbox.top + bbox.bottom) / 2) * scale : 0;
  const lineTop = rect.top + offset; // viewport coords
  if (!force && lineTop >= viewportH * LOW && lineTop <= viewportH * HIGH) return null;
  return Math.max(0, scrollY + lineTop - viewportH * TARGET);
}

export interface FollowOptions {
  getImages: () => HTMLImageElement[];
  onPausedChange?: (paused: boolean) => void;
}

export interface FollowController {
  onActiveLine(line: ActiveLine | null): void;
  onArtPause(p: ArtPause | null): void;
  resume(): void;
  setEnabled(enabled: boolean): void;
  isPaused(): boolean;
  dispose(): void;
}

export function createFollowController(opts: FollowOptions): FollowController {
  let enabled = true;
  let paused = false;
  let lastLine = -1;
  let programmatic = false;
  let progTimer: ReturnType<typeof setTimeout> | undefined;
  let reducedTimer: ReturnType<typeof setTimeout> | undefined;

  const setPaused = (v: boolean) => {
    if (paused === v) return;
    paused = v;
    opts.onPausedChange?.(v);
  };
  const pause = (e: Event) => {
    if (trusted(e)) setPaused(true);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.target instanceof Element && e.target.id === PLAYER_HOST_ID) return;
    if (NAV_KEYS.has(e.key)) pause(e);
  };
  const onScroll = () => {
    // scrollTo-caused scroll events are ignored (they never pause); user input pauses via wheel/touch/key.
    if (programmatic) {
      clearTimeout(progTimer);
      progTimer = setTimeout(() => (programmatic = false), 150);
    }
  };

  window.addEventListener("wheel", pause, { passive: true });
  window.addEventListener("touchmove", pause, { passive: true });
  window.addEventListener("keydown", onKey);
  window.addEventListener("scroll", onScroll, { passive: true });

  // Art-pause glide state.
  let glideKey = -1;
  let raf = 0;
  let glide: { p: ArtPause; at: number; fromY: number; toY: number } | null = null;

  const stopGlide = () => {
    clearTimeout(reducedTimer);
    reducedTimer = undefined;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    glide = null;
  };
  const glideTarget = (line: ActiveLine): number | null => {
    const img = opts.getImages()[line.image_index];
    if (!img) return null;
    return targetScrollY(img, line.bbox, window.innerHeight, window.scrollY, true);
  };
  const jump = (y: number) => {
    programmatic = true;
    clearTimeout(progTimer);
    progTimer = setTimeout(() => (programmatic = false), 150);
    window.scrollTo({ top: y, behavior: "auto" });
  };
  const tick = () => {
    raf = 0;
    if (!glide || !enabled || paused) return stopGlide();
    const { p, at, fromY, toY } = glide;
    const pos = p.positionMs + (performance.now() - at) * p.rate;
    const span = p.endMs - p.startMs;
    // A non-positive rate would never reach the end: just land on the target
    const t = span > 0 && p.rate > 0 ? Math.min(1, Math.max(0, (pos - p.startMs) / span)) : 1;
    jump(fromY + (toY - fromY) * t);
    if (t < 1) raf = requestAnimationFrame(tick);
    else glide = null;
  };

  const scrollNow = (line: ActiveLine) => {
    const img = opts.getImages()[line.image_index];
    if (!img) return;
    const y = targetScrollY(img, line.bbox, window.innerHeight, window.scrollY);
    if (y === null) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    programmatic = true;
    clearTimeout(progTimer);
    progTimer = setTimeout(() => (programmatic = false), 1200);
    window.scrollTo({ top: y, behavior: reduced ? "auto" : "smooth" });
  };

  return {
    onArtPause(p) {
      if (!p || !p.playing) {
        stopGlide();
        if (!p) glideKey = -1;
        return;
      }
      if (!enabled || paused) return stopGlide();
      const key = p.toLine.line_index;
      if (key === glideKey) {
        // Same pause: refresh extrapolation base (handles seeks within the gap and rate changes).
        if (glide) glide = { ...glide, p, at: performance.now() };
        return;
      }
      glideKey = key;
      stopGlide();
      const toY = glideTarget(p.toLine);
      if (toY === null) return;
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
      if (reduced) {
        // Jump once at the end of the pause.
        const wait = Math.max(0, (p.endMs - p.positionMs) / (p.rate || 1));
        glide = { p, at: performance.now(), fromY: window.scrollY, toY };
        raf = 0;
        reducedTimer = setTimeout(() => {
          reducedTimer = undefined;
          if (enabled && !paused) jump(toY);
          glide = null;
        }, wait);
        return;
      }
      glide = { p, at: performance.now(), fromY: window.scrollY, toY };
      raf = requestAnimationFrame(tick);
    },
    onActiveLine(line) {
      if (!line) return;
      if (line.line_index === lastLine) return;
      lastLine = line.line_index;
      if (enabled && !paused) scrollNow(line);
    },
    resume() {
      setPaused(false);
      lastLine = -1;
    },
    setEnabled(v) {
      enabled = v;
    },
    isPaused: () => paused,
    dispose() {
      stopGlide();
      clearTimeout(progTimer);
      window.removeEventListener("wheel", pause);
      window.removeEventListener("touchmove", pause);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll);
    },
  };
}
