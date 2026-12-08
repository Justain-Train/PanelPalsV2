"""
Ambience beds for chapter narration.

Pure logic: no network, no config. Keyword rules pick a looping background bed
(rain, night, crowd...) for a run of panels, and AmbienceLibrary loads
pre-made bed files from a local directory. Silence is a valid answer: weak or
conflicting evidence gives no bed.
"""

import io
import logging
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from pydub import AudioSegment

from backend.services.tts import is_mp3

logger = logging.getLogger(__name__)

BEDS = ("rain", "night", "crowd", "forest", "room", "wind", "system")

# Total keyword hits needed before a bed is chosen
MIN_BED_HITS = 2

# Bed files are small loops; refuse anything bigger or longer
MAX_AMBIENCE_BYTES = 10 * 1024 * 1024
MAX_AMBIENCE_SECONDS = 60
AMBIENCE_MIN_BED_MS = 3000


def _rules(*words: str) -> List[re.Pattern]:
    return [re.compile(rf"\b{w}\b") for w in words]


# Whole-word regexes on uppercase text
BED_RULES: Dict[str, List[re.Pattern]] = {
    "rain": _rules("RAIN", "RAINING", "DOWNPOUR", "DRIZZLE", "STORM", "THUNDER"),
    "night": _rules("NIGHT", "MIDNIGHT", "MOON", "STARS"),
    "crowd": _rules("MARKET", "CROWD", "TAVERN", "FESTIVAL", "STREET", "PLAZA"),
    "forest": _rules("FOREST", "WOODS", "TREES"),
    "room": _rules("OFFICE", "ROOM", "STUDY", "LIBRARY"),
    "wind": _rules("WIND", "CLIFF", "MOUNTAIN", "BLIZZARD"),
    "system": _rules("NOTIFICATION", "SKILL", "RP", "LEVEL", "QUEST", "STATUS", "DING", "BEEP"),
}

BED_PROMPTS: Dict[str, List[str]] = {
    "rain": ["steady light rain ambience, seamless loop, no music, no voices", "rain falling on a rooftop, seamless loop, no music, no voices"],
    "night": ["quiet night ambience with crickets, seamless loop, no music, no voices", "calm nighttime outdoor ambience, seamless loop, no music, no voices"],
    "crowd": ["busy market crowd murmur, seamless loop, no music, no intelligible speech", "lively street crowd ambience, seamless loop, no music, no intelligible speech"],
    "forest": ["forest ambience with birds and rustling leaves, seamless loop, no music, no voices", "quiet woodland ambience, seamless loop, no music, no voices"],
    "room": ["quiet indoor room tone, seamless loop, no music, no voices", "soft office room ambience, seamless loop, no music, no voices"],
    "wind": ["steady wind blowing, seamless loop, no music, no voices", "high altitude wind ambience, seamless loop, no music, no voices"],
    "system": ["soft futuristic digital hum, seamless loop, no music, no voices", "quiet electronic interface ambience, seamless loop, no music, no voices"],
}


def bed_hits(texts: Iterable[str], sfx_words: Iterable[str] = ()) -> Dict[str, int]:
    """Keyword hit count per bed over the texts (and canonical SFX words)."""
    blob = "\n".join(list(texts) + list(sfx_words)).upper()
    return {bed: sum(len(rule.findall(blob)) for rule in rules) for bed, rules in BED_RULES.items()}


def pick_bed(texts: Iterable[str], sfx_words: Iterable[str] = ()) -> Optional[str]:
    """Bed with the most hits; None under MIN_BED_HITS total hits or on a tie."""
    hits = bed_hits(texts, sfx_words)
    best = max(hits.values(), default=0)
    if best < MIN_BED_HITS:
        return None
    winners = [bed for bed, count in hits.items() if count == best]
    return winners[0] if len(winners) == 1 else None


class AmbienceLibrary:
    """Loads pre-made `<bed>_<n>.mp3` files from a local directory (never the network)."""

    def __init__(self, directory: Path, rng: Optional[random.Random] = None):
        self.directory = Path(directory)
        self.rng = rng or random.Random()

    def _candidates(self, bed: str) -> List[Path]:
        pattern = re.compile(rf"{re.escape(bed)}_\d+\.mp3")
        try:
            return sorted(p for p in self.directory.iterdir() if pattern.fullmatch(p.name) and p.is_file())
        except OSError:
            return []

    def get(self, bed: Optional[str]) -> Optional[AudioSegment]:
        """A random decoded clip for the bed, or None (unknown bed, no files, bad file)."""
        if bed not in BEDS:
            return None
        files = self._candidates(bed)
        if not files:
            return None
        path = self.rng.choice(files)
        try:
            if path.stat().st_size > MAX_AMBIENCE_BYTES:
                logger.warning(f"Ambience file too large, skipping: {path.name}")
                return None
            with open(path, "rb") as f:
                data = f.read(MAX_AMBIENCE_BYTES + 1)
            if len(data) > MAX_AMBIENCE_BYTES or not is_mp3(data):
                logger.warning(f"Ambience file rejected: {path.name}")
                return None
            segment = AudioSegment.from_file(io.BytesIO(data), format="mp3", duration=MAX_AMBIENCE_SECONDS)
            if len(segment) < AMBIENCE_MIN_BED_MS:
                logger.warning(f"Ambience file too short, skipping: {path.name}")
                return None
            return segment
        except Exception as e:
            logger.warning(f"Could not load ambience {path.name}: {e}")
            return None
