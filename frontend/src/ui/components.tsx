import type { ComponentChildren } from "preact";
import type { PlayerState } from "../shared/protocol";

export const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];

export function IconButton(props: {
  label: string;
  onClick: (e: Event) => void;
  children: ComponentChildren;
  primary?: boolean;
  large?: boolean;
  disabled?: boolean;
  busy?: boolean;
}) {
  const cls = "pp-btn" + (props.primary ? " primary" : "") + (props.large ? " large" : "");
  return (
    <button type="button" class={cls} aria-label={props.label} title={props.label} disabled={props.disabled || props.busy} aria-busy={props.busy ? "true" : undefined} onClick={props.onClick}>
      {props.busy ? <span class="pp-spinner" /> : props.children}
    </button>
  );
}

export function SpeedSelector(props: { rate: number; onChange: (rate: number, e: Event) => void }) {
  const rates = RATES.includes(props.rate) ? RATES : [...RATES, props.rate].sort((a, b) => a - b);
  return (
    <select
      class="pp-select"
      aria-label="Playback speed"
      value={String(props.rate)}
      onChange={(e) => props.onChange(Number((e.currentTarget as HTMLSelectElement).value), e)}
    >
      {rates.map((r) => (
        <option value={String(r)}>{r}x</option>
      ))}
    </select>
  );
}

export function ProgressBar(props: { positionMs: number; bufferedMs: number; durationKnownMs?: number }) {
  const total = Math.max(props.durationKnownMs ?? 0, props.bufferedMs, props.positionMs, 1);
  const pos = Math.min(100, (props.positionMs / total) * 100);
  const buf = Math.min(100, (props.bufferedMs / total) * 100);
  return (
    <div
      class="pp-progress"
      role="progressbar"
      aria-label="Playback progress"
      aria-valuemin={0}
      aria-valuemax={Math.round(total / 1000)}
      aria-valuenow={Math.round(props.positionMs / 1000)}
    >
      <div class="buf" style={{ width: `${buf}%` }} />
      <div class="pos" style={{ width: `${pos}%` }} />
    </div>
  );
}

export function StatusLine(props: { state: PlayerState; onRetry: (e: Event) => void }) {
  const { status } = props.state;
  if (status === "loading") {
    return <div class="pp-status" role="status"><span class="pp-spinner" />Processing chapter…</div>;
  }
  if (status === "buffering") {
    return <div class="pp-status" role="status"><span class="pp-spinner" />Buffering…</div>;
  }
  if (status === "error") {
    return (
      <div class="pp-status error" role="alert">
        <span class="pp-grow">{props.state.errorMessage || "Something went wrong"}</span>
        <button type="button" class="pp-text-btn" onClick={props.onRetry}>Retry</button>
      </div>
    );
  }
  if (status === "paused" && props.state.errorMessage) {
    return <div class="pp-status" role="status">{props.state.errorMessage}</div>;
  }
  if (status === "ended") return <div class="pp-status" role="status">Finished</div>;
  return null;
}
