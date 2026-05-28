from io import BytesIO

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app


def client() -> TestClient:
    return TestClient(create_app(seed=True))


def test_image_analysis_endpoint_accepts_upload() -> None:
    image = np.full((120, 180, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (120, 90), (255, 255, 255), -1)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    api = client()
    response = api.post(
        "/analysis/image",
        files={"file": ("frame.jpg", BytesIO(encoded.tobytes()), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["image_id"].endswith(".jpg")
    assert body["width"] == 180
    assert body["height"] == 120
    assert body["overlay_uri"].startswith("/artifacts/overlays/")
    assert "trace_id" in body

    overlay = api.get(body["overlay_uri"])

    assert overlay.status_code == 200
    assert overlay.headers["content-type"] == "image/jpeg"


def test_production_analytics_routes_are_available() -> None:
    api = client()

    assert api.get("/analytics/entry-exit").status_code == 200
    assert api.get("/analytics/heatmap").status_code == 200
    prediction = api.get("/analytics/predictions/occupancy?horizon_minutes=60")

    assert prediction.status_code == 200
    assert prediction.json()["method"] == "current-state-baseline"
