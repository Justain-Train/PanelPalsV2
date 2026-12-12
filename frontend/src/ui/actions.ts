import type { PlayerCommand, PlayerState } from "../shared/protocol";

export interface PrimaryAction {
  label: string;
  playing: boolean;
  disabled: boolean;
  busy: boolean;
  command: PlayerCommand;
}

/** What the main play/pause button does for a given state. */
export function primaryAction(state: PlayerState): PrimaryAction {
  switch (state.status) {
    case "buffering":
      // Pausing mid-chapter is free (no backend call), so stay clickable while rebuffering
      return { label: "Pause (buffering)", playing: true, disabled: false, busy: true, command: { kind: "PLAYER_PAUSE" } };
    case "playing":
      return { label: "Pause", playing: true, disabled: false, busy: false, command: { kind: "PLAYER_PAUSE" } };
    case "paused":
      return { label: "Play", playing: false, disabled: false, busy: false, command: { kind: "PLAYER_RESUME" } };
    case "loading":
      return { label: "Processing", playing: false, disabled: true, busy: true, command: { kind: "PLAYER_GET_STATE" } };
    default:
      return { label: "Play", playing: false, disabled: false, busy: false, command: { kind: "PLAYER_PLAY" } };
  }
}
