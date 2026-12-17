"""Central configuration. Override paths and options with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("EGID_MODELS_DIR", ROOT / "models"))


@dataclass(frozen=True)
class Settings:
    """Runtime settings.

    ``face_threshold`` is the cosine-similarity threshold inherited unchanged from the
    original prototype. It has **not** been calibrated on a labelled evaluation set.
    """

    card_model: Path = MODELS_DIR / "card_detector.pt"
    field_model: Path = MODELS_DIR / "field_detector.pt"
    digit_model: Path = MODELS_DIR / "digit_detector.pt"

    card_conf: float = 0.25
    field_conf: float = 0.25
    digit_conf: float = 0.25

    ocr_languages: tuple[str, ...] = ("ar", "en")
    use_gpu: bool = os.environ.get("EGID_USE_GPU", "0") == "1"

    face_model_pack: str = "buffalo_l"
    face_det_size: tuple[int, int] = (320, 320)
    face_threshold: float = 0.35

    capture_seconds: int = 5
    min_face_frames: int = 5
