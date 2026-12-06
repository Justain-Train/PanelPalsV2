"""
Scene segmentation for ambience beds.

Pure logic: no network, no config. Groups consecutive panels into scenes using
caption time markers, brightness jumps and fade/blank transition panels, then
asks ambience.pick_bed for one bed per scene.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from PIL import Image, ImageStat

from backend.services.ambience import pick_bed

THUMB_SIZE = 32

# Luma rule: mean luma of the LUMA_WINDOW panels before vs after a panel. Per-panel
# deltas fired every ~3 panels on a real chapter; windowed 45 + 8-panel minimum
# matched the one dark sequence there.
LUMA_WINDOW = 6
LUMA_WINDOW_JUMP = 45
MIN_SCENE_PANELS = 8  # since the last luma boundary; time-marker boundaries are exempt

# Only near-black panels are fades; white panels are usually plain gutters (and
# were ~6% of a real chapter), so they stay in the scene.
TRANSITION_LUMA_LOW = 20

TIME_MARKERS = re.compile(
    r"\b(?:LATER|MEANWHILE|NEXT DAY|THE NEXT MORNING|NIGHT|MORNING|EVENING"
    r"|DAYS? LATER|YEARS? LATER|FLASHBACK)\b"
)


@dataclass
class PanelSignals:
    panel_id: str
    luma: float
    caption_texts: List[str]  # background/narration text only, never dialogue
    texts: List[str]  # all text in the panel


@dataclass
class Scene:
    first_panel: int  # indices into the signals list, inclusive
    last_panel: int
    bed: Optional[str]


def panel_signals(panel_id: str, img: Image.Image, caption_texts: Sequence[str], texts: Sequence[str]) -> PanelSignals:
    """Mean luma from a small greyscale copy; `img` is never modified."""
    thumb = img.copy()  # never modify the caller's image; shrink before converting
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
    thumb = thumb.convert("L")
    luma = float(ImageStat.Stat(thumb).mean[0])
    return PanelSignals(panel_id, luma, list(caption_texts), list(texts))


def is_transition(signals: PanelSignals) -> bool:
    return signals.luma < TRANSITION_LUMA_LOW


def _panel_words(signals: PanelSignals) -> List[str]:
    return list(dict.fromkeys(signals.texts + signals.caption_texts))


def _scene_bed(panels: Sequence[PanelSignals], sfx_words: Dict[str, Sequence[str]]) -> Optional[str]:
    texts: List[str] = []
    sfx: List[str] = []
    for p in panels:
        if is_transition(p):
            continue
        texts.extend(_panel_words(p))
        sfx.extend(sfx_words.get(p.panel_id, ()))
    return pick_bed(texts, sfx)


def _window_luma(signals: Sequence[PanelSignals], lo: int, hi: int) -> Optional[float]:
    lumas = [p.luma for p in signals[max(lo, 0) : hi] if not is_transition(p)]
    return sum(lumas) / len(lumas) if lumas else None


def _luma_peaks(signals: Sequence[PanelSignals]) -> List[int]:
    """Index of the largest window diff inside each run of diffs at/above LUMA_WINDOW_JUMP."""
    diffs = []
    for i in range(len(signals)):
        before = _window_luma(signals, i - LUMA_WINDOW, i)
        after = _window_luma(signals, i, i + LUMA_WINDOW)
        diffs.append(abs(after - before) if before is not None and after is not None and i > 0 else 0.0)
    peaks: List[int] = []
    run: List[int] = []
    for i, d in enumerate(diffs + [0.0]):
        if d >= LUMA_WINDOW_JUMP:
            run.append(i)
        elif run:
            peaks.append(max(run, key=lambda j: diffs[j]))
            run = []
    return peaks


def segment(signals: Sequence[PanelSignals], sfx_words: Optional[Dict[str, Sequence[str]]] = None) -> List[Scene]:
    """Scenes covering every panel in order; `sfx_words` maps panel_id to canonical SFX words."""
    sfx_words = sfx_words or {}
    if not signals:
        return []
    peaks = set(_luma_peaks(signals))
    starts = [0]  # scene start indices
    timed = {0}  # starts caused by a caption time marker (never merged away)
    last_boundary = 0
    last_luma_boundary = 0

    for i in range(1, len(signals)):
        panel = signals[i]
        boundary = False
        if not is_transition(panel) and any(TIME_MARKERS.search(c.upper()) for c in panel.caption_texts):
            boundary = True
            timed.add(i)
        elif i in peaks and i - last_luma_boundary >= MIN_SCENE_PANELS:
            boundary = True
            last_luma_boundary = i
        elif is_transition(panel):
            boundary = i - last_boundary >= MIN_SCENE_PANELS
        else:
            # A strong keyword for a different bed splits the scene
            current = _scene_bed(signals[starts[-1] : i], sfx_words)
            strong = pick_bed(_panel_words(panel), sfx_words.get(panel.panel_id, ()))
            boundary = current is not None and strong is not None and strong != current
        if boundary:
            starts.append(i)
            last_boundary = i

    # Merge scenes shorter than MIN_SCENE_PANELS into a neighbour (time-marker starts are kept)
    n = len(signals)
    while len(starts) > 1:
        ends = starts[1:] + [n]
        short = next((k for k, (st, en) in enumerate(zip(starts, ends)) if en - st < MIN_SCENE_PANELS and st not in timed), None)
        if short is None:
            break
        del starts[short if short == 0 else short]
        if short == 0:
            starts[0] = 0
        # short > 0: its panels fall into the previous scene
    ends = starts[1:] + [n]
    return [Scene(st, en - 1, _scene_bed(signals[st:en], sfx_words)) for st, en in zip(starts, ends)]
