"""YOLOv8 detectors: card (and side), text fields, and national-ID digits.

Weights are loaded lazily on first use so importing this module is cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import Box, clamp_box, digits_left_to_right


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: Box


class _YoloDetector:
    agnostic_nms = False  # suppress overlapping boxes across classes

    def __init__(self, weights: Path, conf: float) -> None:
        self._weights = Path(weights)
        self._conf = conf
        self._model = None

    def _predict(self, image_bgr: np.ndarray) -> list[Detection]:
        if self._model is None:
            if not self._weights.exists():
                raise FileNotFoundError(
                    f"Model weights not found: {self._weights}. "
                    "Set EGID_MODELS_DIR or restore the files in models/."
                )
            from ultralytics import YOLO  # imported lazily: heavy

            self._model = YOLO(str(self._weights))
        result = self._model.predict(
            image_bgr, conf=self._conf, agnostic_nms=self.agnostic_nms, verbose=False
        )[0]
        height, width = image_bgr.shape[:2]
        return [
            Detection(
                label=result.names[int(b.cls[0])],
                confidence=float(b.conf[0]),
                box=clamp_box(b.xyxy[0].tolist(), width, height),
            )
            for b in result.boxes
        ]


class CardDetector(_YoloDetector):
    """Finds the card and its side/orientation (labels such as ``front-up``)."""

    def detect(self, image_bgr: np.ndarray) -> Detection | None:
        detections = self._predict(image_bgr)
        return max(detections, key=lambda d: d.confidence, default=None)


class FieldDetector(_YoloDetector):
    """Finds labelled regions on the card (``firstName``, ``lastName``, ``nid``, ``photo``...)."""

    def detect(self, card_bgr: np.ndarray) -> dict[str, Detection]:
        best: dict[str, Detection] = {}
        for det in self._predict(card_bgr):
            if det.label not in best or det.confidence > best[det.label].confidence:
                best[det.label] = det
        return best


class DigitReader(_YoloDetector):
    """Reads a number by detecting each digit and ordering the boxes left to right."""

    agnostic_nms = True  # one position on the card holds exactly one digit

    def read(self, number_crop_bgr: np.ndarray) -> str:
        found = [
            (det.label, float(det.box[0]))
            for det in self._predict(number_crop_bgr)
            if det.label.isdigit()
        ]
        return digits_left_to_right(found)
