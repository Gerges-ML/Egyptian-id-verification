"""Face matching decisions (numpy only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings (does not assume they are normalised)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        raise ValueError("cannot compare a zero vector")
    return float(np.dot(a, b) / denom)


@dataclass(frozen=True)
class FaceDecision:
    matched: bool
    similarity: float | None  # median over the frames that contained a face
    frames_used: int
    reason: str


def decide_face_match(
    similarities: Sequence[float], threshold: float, min_frames: int
) -> FaceDecision:
    """Decide from per-frame similarities.

    Uses the median instead of a single frame so one lucky or unlucky frame cannot
    decide the result, and refuses to decide on too few frames.
    """
    n = len(similarities)
    if n < min_frames:
        return FaceDecision(False, None, n, f"only {n} usable frames, need {min_frames}")
    value = float(median(similarities))
    matched = value >= threshold
    reason = "similarity at or above threshold" if matched else "similarity below threshold"
    return FaceDecision(matched, value, n, reason)
