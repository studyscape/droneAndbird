"""
API Tests
---------
Run with:
    cd backend
    pytest tests/test_api.py -v

NOTE: These tests use an in-memory SQLite database and a mocked model,
so you do NOT need model.pth or scaler.pkl to run them.
"""

import io
import json
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# ── Override DB before importing the app ──────────────────────────
TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine       = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestSessionLocal  = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Mock the model so tests work without model.pth ────────────────
MOCK_RESULT = {
    "predicted_class": 1,
    "class_name":      "Drone",
    "confidence":      0.92,
    "probabilities":   [0.03, 0.92, 0.03, 0.02],
}


@pytest.fixture(scope="module", autouse=True)
def setup():
    """Create tables once for the whole test module."""
    from app.db.database import Base
    from app.db import models  # noqa
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture(scope="module")
def client():
    from app.main import app
    from app.db.database import get_db

    app.dependency_overrides[get_db] = override_get_db

    with patch("app.services.inference.run_inference", return_value=MOCK_RESULT), \
         patch("app.api.routes.run_inference",          return_value=MOCK_RESULT):
        with TestClient(app) as c:
            yield c


# ── Health ────────────────────────────────────────────────────────

def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200


# ── Detection — JSON ──────────────────────────────────────────────

def test_detect_json_flat(client):
    """300 floats → classify."""
    signal = list(np.random.rand(300).astype(float))
    r = client.post("/api/detect", json={"signal": signal})
    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] == "Drone"
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["probabilities"]) == 4


def test_detect_json_nested(client):
    """100×3 nested list → classify."""
    signal = np.random.rand(100, 3).tolist()
    r = client.post("/api/detect", json={"signal": signal, "true_label": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["is_correct"] is True   # mock predicts 1, true_label=1


def test_detect_json_wrong_shape(client):
    """Too few values → 422."""
    r = client.post("/api/detect", json={"signal": [0.1, 0.2]})
    assert r.status_code == 422


# ── Detection — .npy file upload ─────────────────────────────────

def test_detect_file(client):
    arr  = np.random.rand(100, 3).astype(np.float32)
    buf  = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)

    r = client.post(
        "/api/detect/file",
        files={"file": ("signal.npy", buf, "application/octet-stream")},
    )
    assert r.status_code == 200
    assert r.json()["class_name"] == "Drone"


def test_detect_file_wrong_extension(client):
    r = client.post(
        "/api/detect/file",
        files={"file": ("signal.txt", b"data", "text/plain")},
    )
    assert r.status_code == 400


# ── History ───────────────────────────────────────────────────────

def test_get_history(client):
    r = client.get("/api/history")
    assert r.status_code == 200
    body = r.json()
    assert "total" in body
    assert isinstance(body["detections"], list)


def test_get_history_filter_class(client):
    r = client.get("/api/history?object_type=Drone")
    assert r.status_code == 200
    for det in r.json()["detections"]:
        assert det["class_name"] == "Drone"


def test_get_history_filter_invalid_class(client):
    r = client.get("/api/history?object_type=Helicopter")
    assert r.status_code == 400


def test_clear_history(client):
    # First make sure there's something in history
    signal = list(np.random.rand(300).astype(float))
    client.post("/api/detect", json={"signal": signal})

    r = client.delete("/api/history")
    assert r.status_code == 200
    assert r.json()["deleted"] >= 0

    # Confirm it's empty
    r2 = client.get("/api/history")
    assert r2.json()["total"] == 0


# ── Stats ─────────────────────────────────────────────────────────

def test_get_stats(client):
    # Add a detection first
    signal = list(np.random.rand(300).astype(float))
    client.post("/api/detect", json={"signal": signal})

    r = client.get("/api/stats")
    assert r.status_code == 200
    body = r.json()
    for key in ["total", "drones", "birds", "aircraft", "stealth_uav",
                "avg_confidence", "time_series"]:
        assert key in body


# ── Settings ──────────────────────────────────────────────────────

def test_get_settings(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert body["scan_mode"] in ("auto", "manual")


def test_update_settings(client):
    r = client.patch("/api/settings", json={
        "scan_mode":           "auto",
        "detection_threshold": 0.90,
        "radar_sensitivity":   0.80,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["scan_mode"] == "auto"
    assert body["detection_threshold"] == 0.90


def test_update_settings_invalid_mode(client):
    r = client.patch("/api/settings", json={"scan_mode": "turbo"})
    assert r.status_code == 422


# ── Scan mode ─────────────────────────────────────────────────────

def test_set_scan_mode_auto(client):
    r = client.post("/api/scan/mode", json={"mode": "auto"})
    assert r.status_code == 200
    assert r.json()["scan_mode"] == "auto"


def test_set_scan_mode_manual(client):
    r = client.post("/api/scan/mode", json={"mode": "manual"})
    assert r.status_code == 200
    assert r.json()["scan_mode"] == "manual"


def test_set_scan_mode_invalid(client):
    r = client.post("/api/scan/mode", json={"mode": "continuous"})
    assert r.status_code == 422


# ── Model info ────────────────────────────────────────────────────

def test_model_info(client):
    r = client.get("/api/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "MicroDopplerLSTM"
    assert body["num_classes"] == 4