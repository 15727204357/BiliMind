import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass


PRIMARY_OFFSETS = (0, -2, 2, -5, 5)
RETRY_OFFSETS = (0, -2, 2)
SHORTLIST_SIZE = 3
THUMBNAIL_WIDTH = 96
THUMBNAIL_HEIGHT = 54


def heading_key(label: str) -> str:
    label = re.sub(r"^\s*(?:\d+|[一二三四五六七八九十]+)(?:[．、]|\.(?!\d))\s*", "", label)
    return "".join(character for character in label.casefold() if character.isalnum())


def sample_times(center: float, offsets: tuple[int, ...], *, start: float = 0, end: float = math.inf) -> list[float]:
    return [
        round(center + offset, 3) for offset in offsets
        if start <= center + offset < end
    ]


def transcript_retry_time(
    seed: float,
    concept: str,
    segments: list[dict[str, object]],
    chapter_starts: list[float],
) -> tuple[float, float, float, bool] | None:
    """Look for another mention of the concept inside the same time window."""
    def terms(text: str) -> set[str]:
        chinese = re.findall(r"[\u3400-\u9fff]+", text)
        return (set(re.findall(r"[a-z][a-z0-9]{1,}", text.casefold())) - {"vs"}) | {
            part[index:index + 2] for part in chinese for index in range(len(part) - 1)
        }

    target = terms(concept)
    if not target:
        return None
    named_terms = {term for term in target if term.isascii()}
    start = max((point for point in chapter_starts if point <= seed), default=0.0)
    end = min((point for point in chapter_starts if point > seed), default=math.inf)
    mentions = []
    for segment in segments:
        try:
            timestamp = float(str(segment.get("start")))
        except (TypeError, ValueError):
            continue
        if not start <= timestamp < end:
            continue
        matches = target & terms(str(segment.get("text") or ""))
        if matches:
            mentions.append((timestamp, matches))
    mentions.sort(key=lambda item: item[0])
    timestamps = [timestamp for timestamp, _ in mentions]

    def score(center: float) -> tuple[int, int]:
        # Diagrams often build up as the speaker names their parts. Seek near the end of the explanation.
        left = bisect_left(timestamps, center - 10)
        right = bisect_right(timestamps, center + 2)
        terms_in_window = set().union(*(matches for _, matches in mentions[left:right]))
        return len(named_terms & terms_in_window), len(terms_in_window)

    candidates = [timestamp for timestamp in timestamps if abs(timestamp - seed) >= 7]
    if not candidates:
        return None
    center = max(candidates, key=lambda timestamp: (score(timestamp), -abs(timestamp - seed)))
    return center, start, end, score(center)[0] > score(seed)[0]


@dataclass(frozen=True, slots=True)
class FrameQuality:
    pixels: bytes
    sharpness: int

    def resembles(self, other: "FrameQuality") -> bool:
        # Compare small changes as well as the overall layout of a slide.
        total_delta = changed_pixels = 0
        for left, right in zip(self.pixels, other.pixels, strict=True):
            delta = abs(left - right)
            total_delta += delta
            changed_pixels += delta >= 20
        return total_delta <= len(self.pixels) * 3 and changed_pixels <= len(self.pixels) * 0.015


def frame_quality(pgm: bytes) -> FrameQuality | None:
    count = THUMBNAIL_WIDTH * THUMBNAIL_HEIGHT
    header, pixels = pgm[:-count], pgm[-count:]
    if header.split() != [b"P5", str(THUMBNAIL_WIDTH).encode(), str(THUMBNAIL_HEIGHT).encode(), b"255"]:
        return None
    # JPEGs with a flat background can still be useful if a small part contains readable edges.
    edges = [
        max(abs(pixels[index] - pixels[index - 1]), abs(pixels[index] - pixels[index - THUMBNAIL_WIDTH]))
        for index in range(THUMBNAIL_WIDTH + 1, count)
        if index % THUMBNAIL_WIDTH
    ]
    sharpness = sum(edge >= 24 for edge in edges)
    if sharpness < 12 or max(pixels) - min(pixels) < 32:
        return None
    return FrameQuality(pixels, sharpness)
