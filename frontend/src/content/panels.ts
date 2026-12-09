export function collectPanelUrls(doc: ParentNode = document): string[] {
  const base = (doc as Document).baseURI ?? location.href;
  const seen = new Set<string>();
  const urls: string[] = [];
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
    urls.push(abs);
  });
  return urls;
}
