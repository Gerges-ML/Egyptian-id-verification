"""REST API for reading ID cards. Images are processed in memory and never stored.

Run with:  uvicorn egyptian_id.api:app
"""

from __future__ import annotations

import io
import threading
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from . import __version__
from .nid import NationalIdInfo, national_ids_match, parse_national_id
from .pipeline import IdPipeline

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000


class NationalIdRequest(BaseModel):
    national_id: str


class NationalIdResponse(BaseModel):
    well_formed: bool
    birth_date: str | None = None
    gender: str | None = None
    governorate: str | None = None


class CardResponse(BaseModel):
    card_found: bool
    side: str | None
    orientation: str | None
    name: str
    national_id: str
    details: NationalIdResponse
    portrait_found: bool
    matches_entered: bool | None


def _describe(info: NationalIdInfo | None) -> NationalIdResponse:
    if info is None:
        return NationalIdResponse(well_formed=False)
    return NationalIdResponse(
        well_formed=True,
        birth_date=info.birth_date.isoformat(),
        gender=info.gender,
        governorate=info.governorate,
    )


def _decode(data: bytes) -> np.ndarray:
    """Decode an upload into an upright BGR array."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "image dimensions are too large")
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "not a readable image") from error
    return np.asarray(upright)[:, :, ::-1].copy()


def create_app(pipeline: IdPipeline | None = None) -> FastAPI:
    app = FastAPI(
        title="Egyptian ID Reader",
        version=__version__,
        description="Educational prototype. It cannot tell whether a card is genuine.",
    )
    pipeline = pipeline or IdPipeline()  # models load on the first request
    lock = threading.Lock()  # the model wrappers are shared between worker threads

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/national-id/parse", response_model=NationalIdResponse)
    def parse(body: NationalIdRequest):
        return _describe(parse_national_id(body.national_id))

    @app.post("/v1/cards/read", response_model=CardResponse)
    def read_card(
        image: Annotated[UploadFile, File()],
        national_id: Annotated[str | None, Form()] = None,
    ):
        data = image.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file is too large")
        pixels = _decode(data)
        with lock:
            analysis = pipeline.analyze_card(pixels)
        r = analysis.reading
        return CardResponse(
            card_found=r.card_found,
            side=r.side,
            orientation=r.orientation,
            name=r.full_name,
            national_id=r.national_id,
            details=_describe(r.national_id_info),
            portrait_found=analysis.face_embedding is not None,
            matches_entered=(
                national_ids_match(national_id, r.national_id) if national_id else None
            ),
        )

    return app


app = create_app()
