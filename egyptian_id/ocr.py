"""Text reading with EasyOCR (loaded lazily)."""

from __future__ import annotations

import numpy as np


class TextReader:
    def __init__(self, languages: tuple[str, ...], use_gpu: bool = False) -> None:
        self._languages = list(languages)
        self._use_gpu = use_gpu
        self._reader = None

    def read(self, image_bgr: np.ndarray) -> str:
        import cv2

        if self._reader is None:
            import easyocr  # imported lazily: heavy

            self._reader = easyocr.Reader(self._languages, gpu=self._use_gpu)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        parts = self._reader.readtext(gray, detail=0, paragraph=True)
        return " ".join(part.strip() for part in parts).strip()
