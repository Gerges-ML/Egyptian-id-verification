"""End-to-end analysis of one ID-card image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Settings
from .detectors import CardDetector, DigitReader, FieldDetector
from .face import FaceEngine
from .geometry import Box, expand_box, expand_box_height
from .nid import NationalIdInfo, parse_national_id
from .ocr import TextReader


@dataclass(frozen=True)
class IdReading:
    card_found: bool
    side: str | None  # "front" / "back" (from the card detector's label)
    orientation: str | None  # "up" / "left" / "right" / "bottom"
    first_name: str
    last_name: str
    national_id: str  # exactly as read by the digit detector
    national_id_info: NationalIdInfo | None  # None when not well-formed

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()


@dataclass(frozen=True)
class CardAnalysis:
    reading: IdReading
    face_embedding: np.ndarray | None
    card_image: np.ndarray


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


class IdPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        s = self.settings
        self.cards = CardDetector(s.card_model, s.card_conf)
        self.fields = FieldDetector(s.field_model, s.field_conf)
        self.digits = DigitReader(s.digit_model, s.digit_conf)
        self.text = TextReader(s.ocr_languages, s.use_gpu)
        self.faces = FaceEngine(s.face_model_pack, s.face_det_size, s.use_gpu)

    def analyze_card(self, image_bgr: np.ndarray) -> CardAnalysis:
        card = self.cards.detect(image_bgr)
        card_image = _crop(image_bgr, card.box) if card else image_bgr
        if card_image.size == 0:
            card_image = image_bgr
        side, orientation = (card.label.split("-", 1) + [None])[:2] if card else (None, None)

        fields = self.fields.detect(card_image)
        height, width = card_image.shape[:2]

        def read_field(name: str) -> str:
            det = fields.get(name)
            return self.text.read(_crop(card_image, det.box)) if det else ""

        national_id = ""
        if "nid" in fields:
            box = expand_box_height(fields["nid"].box, 1.5, height)
            national_id = self.digits.read(_crop(card_image, box))

        reading = IdReading(
            card_found=card is not None,
            side=side,
            orientation=orientation,
            first_name=read_field("firstName"),
            last_name=read_field("lastName"),
            national_id=national_id,
            national_id_info=parse_national_id(national_id),
        )
        return CardAnalysis(reading, self._id_face(card_image, fields, width, height), card_image)

    def _id_face(self, card_image, fields, width, height) -> np.ndarray | None:
        """Embedding of the portrait: the detected ``photo`` region first, then the whole card."""
        photo = fields.get("photo")
        if photo is not None:
            region = _crop(card_image, expand_box(photo.box, 0.15, width, height))
            if region.size:
                embedding = self.faces.embed(region)
                if embedding is not None:
                    return embedding
        return self.faces.embed(card_image)
