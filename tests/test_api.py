import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from egyptian_id import api
from egyptian_id.nid import parse_national_id
from egyptian_id.pipeline import CardAnalysis, IdReading

VALID = "29901010123453"  # invented


class FakePipeline:
    def analyze_card(self, image_bgr):
        self.seen = image_bgr
        reading = IdReading(True, "front", "up", "Test", "Person", VALID, parse_national_id(VALID))
        return CardAnalysis(reading, np.ones(4), image_bgr)


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture
def client(pipeline):
    return TestClient(api.create_app(pipeline))


def png(color=(255, 0, 0)):
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(stream, format="PNG")
    return stream.getvalue()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_parse_endpoint(client):
    body = client.post("/v1/national-id/parse", json={"national_id": VALID}).json()
    assert body["well_formed"] and body["governorate"] == "Cairo"
    bad = client.post("/v1/national-id/parse", json={"national_id": "1"}).json()
    assert not bad["well_formed"]


def test_read_card_passes_bgr_and_compares_number(client, pipeline):
    response = client.post(
        "/v1/cards/read", files={"image": ("c.png", png())}, data={"national_id": VALID}
    )
    assert response.status_code == 200
    assert response.json()["matches_entered"] is True
    assert pipeline.seen[0, 0].tolist() == [0, 0, 255]  # red, in BGR order


def test_rejects_non_images_and_large_files(client, monkeypatch):
    assert client.post("/v1/cards/read", files={"image": ("x", b"no")}).status_code == 400
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert client.post("/v1/cards/read", files={"image": ("c.png", png())}).status_code == 413
