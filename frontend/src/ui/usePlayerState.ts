import { useEffect, useState } from "preact/hooks";
import { initialPlayerState } from "../shared/protocol";
import type { PlayerCommand, PlayerState, PlayerStateMessage } from "../shared/protocol";

export function sendCommand(cmd: PlayerCommand): Promise<unknown> {
  return Promise.resolve(chrome.runtime.sendMessage(cmd)).catch(() => undefined);
}

export function usePlayerState(): PlayerState {
  const [state, setState] = useState<PlayerState>(initialPlayerState);
  useEffect(() => {
    let alive = true;
    const listener = (msg: { kind?: string }) => {
      if (msg?.kind === "PLAYER_STATE") setState((msg as PlayerStateMessage).state);
      return false;
    };
    chrome.runtime.onMessage.addListener(listener);
    void sendCommand({ kind: "PLAYER_GET_STATE" }).then((s) => {
      if (alive && s && typeof s === "object" && "status" in s) setState(s as PlayerState);
    });
    return () => {
      alive = false;
      chrome.runtime.onMessage.removeListener?.(listener);
    };
  }, []);
  return state;
}
