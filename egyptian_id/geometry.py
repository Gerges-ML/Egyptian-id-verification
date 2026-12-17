"""Small box and ordering helpers (no heavy dependencies)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Box = tuple[int, int, int, int]


def clamp_box(box: Sequence[float], width: int, height: int) -> Box:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return (max(0, x1), max(0, y1), min(width, x2), min(height, y2))


def expand_box_height(box: Sequence[float], scale: float, image_height: int) -> Box:
    """Grow a box vertically around its centre by ``scale`` (clamped to the image)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    centre = y1 + (y2 - y1) // 2
    new_h = int((y2 - y1) * scale)
    return (x1, max(centre - new_h // 2, 0), x2, min(centre + new_h // 2, image_height))


def expand_box(box: Sequence[float], ratio: float, width: int, height: int) -> Box:
    """Grow a box on all sides by ``ratio`` of its width/height (clamped to the image)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    ex, ey = int((x2 - x1) * ratio), int((y2 - y1) * ratio)
    return (max(0, x1 - ex), max(0, y1 - ey), min(width, x2 + ex), min(height, y2 + ey))


def digits_left_to_right(detections: Iterable[tuple[str, float]]) -> str:
    """Join ``(digit, x_position)`` detections into a string ordered by x."""
    return "".join(d for d, _ in sorted(detections, key=lambda item: item[1]))
