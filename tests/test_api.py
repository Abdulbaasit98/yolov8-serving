from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.detector import nms
from app.main import app

BUS = Path(__file__).parent / "data" / "bus.jpg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["classes"] == 80
    assert "CPUExecutionProvider" in body["providers"]


def test_predict_bus_image(client):
    with BUS.open("rb") as f:
        r = client.post("/predict", files={"file": ("bus.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_size"] == {"width": 810, "height": 1080}
    assert body["count"] == 5

    labels = sorted(d["label"] for d in body["detections"])
    assert labels == ["bus", "person", "person", "person", "person"]

    for d in body["detections"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= 810
        assert 0 <= y1 < y2 <= 1080
        assert 0.0 < d["confidence"] <= 1.0


def test_confidence_threshold_filters_all(client):
    with BUS.open("rb") as f:
        r = client.post("/predict?conf=0.99", files={"file": ("bus.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["count"] == 0


def test_rejects_undecodable_bytes(client):
    r = client.post("/predict", files={"file": ("junk.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_rejects_oversized_upload(client):
    big = b"0" * (10 * 1024 * 1024 + 1)
    r = client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
    assert r.status_code == 413


def test_nms_keeps_highest_scoring_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, iou_thr=0.5)
    assert list(keep) == [1, 2]


def test_nms_empty_input():
    keep = nms(np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), 0.5)
    assert keep.size == 0
