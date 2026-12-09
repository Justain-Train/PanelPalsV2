export interface ChapterInfo {
  chapterId: string;
  title: string;
  episode: number;
}

const CHAPTER_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

function prettify(slug: string): string {
  return slug
    .split("-")
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function chapterFromUrl(url: string): ChapterInfo | null {
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return null;
  }
  if (!/(^|\.)webtoons\.com$/.test(u.hostname)) return null;
  const parts = u.pathname.split("/").filter(Boolean);
  if (parts.length < 5 || parts[4] !== "viewer") return null;
  const titleNo = u.searchParams.get("title_no") ?? "";
  const episodeNo = u.searchParams.get("episode_no") ?? "";
  if (!/^\d{1,12}$/.test(titleNo) || !/^\d{1,12}$/.test(episodeNo)) return null;
  const chapterId = `t${titleNo}-e${episodeNo}`;
  if (!CHAPTER_ID_RE.test(chapterId)) return null;
  let series = parts[2] ?? "";
  try {
    series = decodeURIComponent(series);
  } catch {
    // keep raw slug
  }
  return { chapterId, title: prettify(series) || "Untitled", episode: Number(episodeNo) };
}
