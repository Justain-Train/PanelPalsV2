import { render } from "preact";
import tokens from "../ui/tokens.css?inline";
import components from "../ui/components.css?inline";
import { Player } from "./Player";
import { PLAYER_HOST_ID as HOST_ID } from "./follow";

export function mountPlayer(doc: Document = document): HTMLElement {
  const existing = doc.getElementById(HOST_ID);
  if (existing) return existing;
  const host = doc.createElement("div");
  host.id = HOST_ID;
  host.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:2147483647;";
  const root = host.attachShadow({ mode: "closed" });
  const style = doc.createElement("style");
  style.textContent = tokens + components;
  const mountPoint = doc.createElement("div");
  root.append(style, mountPoint);
  doc.documentElement.append(host);
  render(<Player />, mountPoint);
  return host;
}
