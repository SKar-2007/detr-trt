"""FastAPI demo service tests (skipped when the server extra isn't installed)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi", reason="server extra not installed")
pytest.importorskip("httpx", reason="server tests need httpx")

from fastapi.testclient import TestClient  # noqa: E402

from detr_trt.server import create_app  # noqa: E402


@pytest.fixture
def fake_predict():
    def predict(batch: np.ndarray) -> dict[str, np.ndarray]:
        n = batch.shape[0]
        return {
            "dets": np.full((n, 100, 4), 0.25, dtype=np.float32),
            "labels": np.zeros((n, 100, 80), dtype=np.float32),
        }

    return predict


def _png_bytes(width: int = 64, height: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_is_always_ok():
    app = create_app(model="rfdetr-n")
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_predict_before_model_load_returns_503():
    app = create_app(model="rfdetr-n")
    with TestClient(app) as client:
        resp = client.post(
            "/predict", files={"file": ("img.png", _png_bytes(), "image/png")}
        )
        assert resp.status_code == 503


def test_predict_with_injected_backend_returns_json(fake_predict, fake_adapter):
    app = create_app(adapter=fake_adapter, predict_fn=fake_predict)
    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True

        resp = client.post(
            "/predict", files={"file": ("img.png", _png_bytes(), "image/png")}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "injected"
        assert body["image_size"] == {"width": 64, "height": 48}
        assert body["inference_ms"] >= 0
        assert isinstance(body["detections"], list)
        det = body["detections"][0]
        assert {"label", "category_id", "score", "bbox_xyxy"} <= set(det)
        assert len(det["bbox_xyxy"]) == 4
        assert 0.0 <= det["score"] <= 1.0


def test_predict_annotate_returns_png(fake_predict, fake_adapter):
    app = create_app(adapter=fake_adapter, predict_fn=fake_predict)
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            params={"annotate": True},
            files={"file": ("img.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        annotated = Image.open(io.BytesIO(resp.content))
        assert annotated.format == "PNG"


def test_predict_rejects_non_image_payload(fake_predict, fake_adapter):
    app = create_app(adapter=fake_adapter, predict_fn=fake_predict)
    with TestClient(app) as client:
        resp = client.post(
            "/predict", files={"file": ("img.png", b"not an image", "image/png")}
        )
        assert resp.status_code == 400
