"""Face detection and embeddings with InsightFace (loaded lazily).

The pretrained ``buffalo_l`` pack is used as-is: no fine-tuning is done here. Its
pretrained models are licensed for non-commercial research use only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Box


@dataclass(frozen=True)
class FaceResult:
    box: Box
    embedding: np.ndarray


class FaceEngine:
    def __init__(self, model_pack: str, det_size: tuple[int, int], use_gpu: bool = False) -> None:
        self._pack = model_pack
        self._det_size = det_size
        self._use_gpu = use_gpu
        self._app = None

    def _load(self):
        if self._app is None:
            from insightface.app import FaceAnalysis  # imported lazily: heavy

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self._use_gpu
                else ["CPUExecutionProvider"]
            )
            app = FaceAnalysis(name=self._pack, providers=providers)
            app.prepare(ctx_id=0 if self._use_gpu else -1, det_size=self._det_size)
            self._app = app
        return self._app

    def best_face(self, image_bgr: np.ndarray) -> FaceResult | None:
        """Largest face in a BGR image (OpenCV's native channel order), or ``None``."""
        faces = self._load().get(image_bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        return FaceResult((x1, y1, x2, y2), np.asarray(face.embedding))

    def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
        result = self.best_face(image_bgr)
        return None if result is None else result.embedding
