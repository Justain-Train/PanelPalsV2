import { sanitizePanelUrls } from "../shared/panelUrls";

export interface PanelEl {
  url: string;
  img: HTMLImageElement;
}

export function collectPanels(doc: ParentNode = document): PanelEl[] {
  const base = (doc as Document).baseURI ?? location.href;
  const seen = new Set<string>();
  const panels: PanelEl[] = [];
  doc.querySelectorAll<HTMLImageElement>("#_imageList ._images").forEach((img) => {
    const raw = (img.dataset.url || img.getAttribute("src") || "").trim();
    if (!raw) return;
    let abs: string;
    try {
      abs = new URL(raw, base).href;
    } catch {
      return;
    }
    if (seen.has(abs)) return;
    seen.add(abs);
    panels.push({ url: abs, img });
  });
  return panels;
}

export function collectPanelUrls(doc: ParentNode = document): string[] {
  return collectPanels(doc).map((p) => p.url);
}

/** Image elements in the same order/filtering as the uploaded (sanitized) list, so image_index maps 1:1. */
export function collectUploadedImages(doc: ParentNode = document): HTMLImageElement[] {
  const panels = collectPanels(doc);
  const byUrl = new Map<string, HTMLImageElement>();
  for (const p of panels) byUrl.set(p.url, p.img);
  const out: HTMLImageElement[] = [];
  for (const u of sanitizePanelUrls(panels.map((p) => p.url))) {
    const img = byUrl.get(u);
    if (img) out.push(img);
  }
  return out;
}
