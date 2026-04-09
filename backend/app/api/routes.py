"""
API Routes
----------
POST   /api/detect              — classify a signal (JSON body)
POST   /api/detect/file         — classify a .npy file upload
GET    /api/history             — list past detections (with filters)
DELETE /api/history             — clear all detections
GET    /api/stats               — aggregated analytics
GET    /api/settings            — get system config
PATCH  /api/settings            — update system config
POST   /api/scan/mode           — shortcut to switch scan mode
GET    /api/model/info          — LSTM architecture + class info
WS     /api/radar/stream        — real-time radar event stream
"""

import asyncio
import json
import io
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from fastapi import (APIRouter, Depends, File, HTTPException,
                     Query, UploadFile, WebSocket, WebSocketDisconnect)
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Detection, SystemConfig
from app.schemas.schema import (
    DetectionListResponse, DetectionResponse,
    RawSignalRequest, ScanModeRequest,
    SettingsResponse, SettingsUpdate, StatsResponse,
)
from app.services.inference import parse_signal_input, run_inference

router = APIRouter()

CLASS_NAMES = ["Bird", "Drone", "Aircraft", "Stealth UAV"]


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _get_or_create_config(db: Session) -> SystemConfig:
    cfg = db.query(SystemConfig).filter(SystemConfig.id == 1).first()
    if not cfg:
        cfg = SystemConfig(id=1)
        db.add(cfg)
        db.commit()
        db.refresh(cfg)
    return cfg


def _save_detection(db: Session, result: dict, source: str,
                    true_label: Optional[int], signal_raw: Optional[np.ndarray]) -> Detection:
    preview = None
    if signal_raw is not None:
        preview = signal_raw[:10].tolist()   # store first 10 timesteps only

    det = Detection(
        timestamp       = datetime.utcnow(),
        predicted_class = result["predicted_class"],
        class_name      = result["class_name"],
        confidence      = result["confidence"],
        probabilities   = result["probabilities"],
        source          = source,
        true_label      = true_label,
        signal_preview  = preview,
    )
    db.add(det)
    db.commit()
    db.refresh(det)
    return det


def _build_response(det: Detection) -> DetectionResponse:
    is_correct = None
    if det.true_label is not None:
        is_correct = det.predicted_class == det.true_label

    return DetectionResponse(
        id              = det.id,
        timestamp       = det.timestamp,
        predicted_class = det.predicted_class,
        class_name      = det.class_name,
        confidence      = det.confidence,
        probabilities   = det.probabilities,
        source          = det.source,
        true_label      = det.true_label,
        is_correct      = is_correct,
    )


# ─────────────────────────────────────────────────────────────────
# POST /detect  —  classify JSON signal
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/detect",
    response_model=DetectionResponse,
    summary="Classify a radar signal (JSON)",
    tags=["Detection"],
)
def detect_json(body: RawSignalRequest, db: Session = Depends(get_db)):
    """
    Classify a radar micro-Doppler signal provided as JSON.

    **Signal format** (choose one):
    - Flat: `[f1, f2, …, f300]` — 300 floats (100 timesteps × 3 features)
    - Nested: `[[a, v, e], …]` — 100 rows × 3 columns

    **Returns** the predicted class, confidence, and all class probabilities.
    """
    try:
        signal_raw = parse_signal_input(body.signal)
        result     = run_inference(signal_raw)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    det = _save_detection(db, result, body.source or "api", body.true_label, signal_raw)
    return _build_response(det)


# ─────────────────────────────────────────────────────────────────
# POST /detect/file  —  classify uploaded .npy file
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/detect/file",
    response_model=DetectionResponse,
    summary="Classify a radar signal (.npy file upload)",
    tags=["Detection"],
)
async def detect_file(
    file: UploadFile = File(..., description="NumPy .npy file — shape (100, 3)"),
    true_label: Optional[int] = Query(None, ge=0, le=3,
                                      description="Optional ground-truth class (0–3)"),
    db: Session = Depends(get_db),
):
    """
    Upload a `.npy` file containing a (100, 3) radar signal and classify it.

    Useful for testing with real data from the dataset.
    """
    if not file.filename.endswith(".npy"):
        raise HTTPException(status_code=400, detail="Only .npy files are supported.")

    contents = await file.read()
    try:
        arr = np.load(io.BytesIO(contents), allow_pickle=False).astype(np.float32)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse the .npy file.")

    try:
        if arr.ndim == 1:
            arr = arr.reshape(100, 3)
        if arr.shape != (100, 3):
            raise ValueError(f"Expected shape (100, 3), got {arr.shape}.")
        result = run_inference(arr)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    det = _save_detection(db, result, "upload", true_label, arr)
    return _build_response(det)


# ─────────────────────────────────────────────────────────────────
# GET /history
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/history",
    response_model=DetectionListResponse,
    summary="List detection history",
    tags=["History"],
)
def get_history(
    time_filter: Optional[str] = Query(
        None,
        description="Filter by time window: '24h', 'week', 'month'",
        pattern="^(24h|week|month)$",
    ),
    object_type: Optional[str] = Query(
        None,
        description="Filter by class name: 'Bird', 'Drone', 'Aircraft', 'Stealth UAV'",
    ),
    limit:  int = Query(100, ge=1, le=1000, description="Max records to return"),
    offset: int = Query(0,   ge=0,          description="Pagination offset"),
    db: Session = Depends(get_db),
):
    """
    Retrieve past classification results.

    Supports filtering by time window and object type, with pagination.
    """
    q = db.query(Detection)

    if time_filter:
        now = datetime.utcnow()
        delta = {"24h": timedelta(hours=24), "week": timedelta(weeks=1),
                 "month": timedelta(days=30)}[time_filter]
        q = q.filter(Detection.timestamp >= now - delta)

    if object_type:
        if object_type not in CLASS_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown object_type '{object_type}'. Use one of {CLASS_NAMES}.",
            )
        q = q.filter(Detection.class_name == object_type)

    total = q.count()
    rows  = q.order_by(Detection.timestamp.desc()).offset(offset).limit(limit).all()

    return DetectionListResponse(
        total      = total,
        detections = [_build_response(r) for r in rows],
    )


# ─────────────────────────────────────────────────────────────────
# DELETE /history
# ─────────────────────────────────────────────────────────────────

@router.delete(
    "/history",
    summary="Clear all detection history",
    tags=["History"],
)
def clear_history(db: Session = Depends(get_db)):
    """Delete every record from the detections table."""
    deleted = db.query(Detection).delete()
    db.commit()
    return {"deleted": deleted, "message": "Detection history cleared."}


# ─────────────────────────────────────────────────────────────────
# GET /stats
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Aggregated analytics & time-series",
    tags=["Analytics"],
)
def get_stats(
    time_filter: Optional[str] = Query(
        None, pattern="^(24h|week|month)$",
        description="Window for time-series: '24h', 'week', 'month'",
    ),
    db: Session = Depends(get_db),
):
    """
    Returns dashboard-ready aggregated statistics:
    - Total detections, per-class counts
    - Average model confidence
    - Accuracy (only when ground-truth labels are available)
    - Time-series bucket data for charts
    """
    q = db.query(Detection)

    if time_filter:
        now = datetime.utcnow()
        delta = {"24h": timedelta(hours=24), "week": timedelta(weeks=1),
                 "month": timedelta(days=30)}[time_filter]
        q = q.filter(Detection.timestamp >= now - delta)

    rows = q.all()
    total = len(rows)

    counts = {name: 0 for name in CLASS_NAMES}
    conf_sum, labeled, correct = 0.0, 0, 0

    for r in rows:
        counts[r.class_name] = counts.get(r.class_name, 0) + 1
        conf_sum += r.confidence
        if r.true_label is not None:
            labeled += 1
            if r.predicted_class == r.true_label:
                correct += 1

    avg_conf = (conf_sum / total) if total else 0.0
    accuracy = (correct / labeled) if labeled else None

    # ── Time-series bucketing ──────────────────────────────────────
    # Bucket into ~12 points. Bucket size depends on the filter window.
    now = datetime.utcnow()
    if time_filter == "24h" or not time_filter:
        bucket_hours = 2
        num_buckets  = 12
    elif time_filter == "week":
        bucket_hours = 14
        num_buckets  = 12
    else:  # month
        bucket_hours = 60
        num_buckets  = 12

    buckets = []
    for i in range(num_buckets):
        end   = now - timedelta(hours=bucket_hours * (num_buckets - 1 - i))
        start = end - timedelta(hours=bucket_hours)
        label = end.strftime("%H:%M") if time_filter in ("24h", None) else end.strftime("%b %d")
        drone_cnt = sum(1 for r in rows if r.class_name == "Drone" and start <= r.timestamp < end)
        bird_cnt  = sum(1 for r in rows if r.class_name == "Bird"  and start <= r.timestamp < end)
        buckets.append({"time": label, "drones": drone_cnt, "birds": bird_cnt})

    return StatsResponse(
        total          = total,
        drones         = counts.get("Drone", 0),
        birds          = counts.get("Bird", 0),
        aircraft       = counts.get("Aircraft", 0),
        stealth_uav    = counts.get("Stealth UAV", 0),
        avg_confidence = round(avg_conf * 100, 2),
        accuracy       = round(accuracy * 100, 2) if accuracy is not None else None,
        time_series    = buckets,
    )


# ─────────────────────────────────────────────────────────────────
# GET /settings  &  PATCH /settings
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/settings",
    response_model=SettingsResponse,
    summary="Get system configuration",
    tags=["Settings"],
)
def get_settings(db: Session = Depends(get_db)):
    """Returns current scan mode, detection threshold, and radar sensitivity."""
    cfg = _get_or_create_config(db)
    return SettingsResponse.model_validate(cfg)


@router.patch(
    "/settings",
    response_model=SettingsResponse,
    summary="Update system configuration",
    tags=["Settings"],
)
def update_settings(body: SettingsUpdate, db: Session = Depends(get_db)):
    """
    Update one or more settings. Only provided fields are changed.

    - **scan_mode**: `"auto"` (continuous) or `"manual"` (on-demand)
    - **detection_threshold**: minimum confidence to accept a detection (0–1)
    - **radar_sensitivity**: controls radar sweep aggressiveness (0–1)
    """
    cfg = _get_or_create_config(db)

    if body.scan_mode is not None:
        cfg.scan_mode = body.scan_mode
    if body.detection_threshold is not None:
        cfg.detection_threshold = body.detection_threshold
    if body.radar_sensitivity is not None:
        cfg.radar_sensitivity = body.radar_sensitivity

    cfg.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(cfg)
    return SettingsResponse.model_validate(cfg)


# ─────────────────────────────────────────────────────────────────
# POST /scan/mode  —  shortcut
# ─────────────────────────────────────────────────────────────────

@router.post(
    "/scan/mode",
    summary="Switch scan mode (auto / manual)",
    tags=["Settings"],
)
def set_scan_mode(body: ScanModeRequest, db: Session = Depends(get_db)):
    """Quick shortcut to switch between `auto` and `manual` scan modes."""
    cfg = _get_or_create_config(db)
    cfg.scan_mode  = body.mode
    cfg.updated_at = datetime.utcnow()
    db.commit()
    return {"scan_mode": cfg.scan_mode, "message": f"Scan mode set to '{body.mode}'."}


# ─────────────────────────────────────────────────────────────────
# GET /model/info
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/model/info",
    summary="LSTM model information",
    tags=["Model"],
)
def model_info():
    """Returns model architecture details and class mapping."""
    return {
        "model":       "MicroDopplerLSTM",
        "input_shape": "(100, 3)",
        "hidden_size": 64,
        "num_layers":  2,
        "dropout":     0.3,
        "num_classes": 4,
        "classes": {
            0: {"name": "Bird",        "icon": "🦅"},
            1: {"name": "Drone",       "icon": "🚁"},
            2: {"name": "Aircraft",    "icon": "✈️"},
            3: {"name": "Stealth UAV", "icon": "🛸"},
        },
        "features": ["Amplitude", "Velocity", "Energy"],
    }


# ─────────────────────────────────────────────────────────────────
# WS /radar/stream  —  real-time radar event stream
# ─────────────────────────────────────────────────────────────────

@router.websocket("/radar/stream")
async def radar_stream(websocket: WebSocket, db: Session = Depends(get_db)):
    """
    WebSocket: real-time radar sweep + detection events.

    Connect with:
        ws://localhost:8000/api/radar/stream

    Message types pushed to the client:
    ┌─────────────┬──────────────────────────────────────────────────┐
    │ event_type  │ payload fields                                   │
    ├─────────────┼──────────────────────────────────────────────────┤
    │ heartbeat   │ timestamp                                        │
    │ sweep       │ timestamp, angle (degrees, 0–360)                │
    │ detection   │ timestamp, x, y, object_type, confidence,        │
    │             │ predicted_class, probabilities                   │
    └─────────────┴──────────────────────────────────────────────────┘

    Client can send:
    { "action": "ping" }   → server replies { "event_type": "pong" }
    """
    await websocket.accept()

    cfg = _get_or_create_config(db)
    sweep_angle  = 0.0
    tick         = 0

    try:
        while True:
            # ── Handle incoming client messages (non-blocking) ──────
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.05)
                msg = json.loads(raw)
                if msg.get("action") == "ping":
                    await websocket.send_json({"event_type": "pong",
                                               "timestamp": datetime.utcnow().isoformat()})
            except asyncio.TimeoutError:
                pass

            tick += 1
            now = datetime.utcnow().isoformat()

            # ── Heartbeat every 10 ticks (~2 s) ────────────────────
            if tick % 10 == 0:
                await websocket.send_json({"event_type": "heartbeat", "timestamp": now})

            # ── Sweep event every tick (~0.2 s) ────────────────────
            sweep_angle = (sweep_angle + 3.6) % 360
            await websocket.send_json({
                "event_type": "sweep",
                "timestamp":  now,
                "angle":      round(sweep_angle, 1),
            })

            # ── Simulated detection (auto mode) ────────────────────
            # In production: replace this block with your real radar feed.
            # Read incoming signal → call run_inference() → push result.
            cfg = _get_or_create_config(db)
            if cfg.scan_mode == "auto" and random.random() < 0.04:
                angle_rad  = math.radians(sweep_angle)
                dist       = random.uniform(0.2, 0.9)
                x          = round(dist * math.cos(angle_rad), 3)
                y          = round(dist * math.sin(angle_rad), 3)
                sim_class  = random.choices(range(4), weights=[0.4, 0.3, 0.2, 0.1])[0]
                confidence = round(random.uniform(0.70, 0.99), 3)

                event = {
                    "event_type":     "detection",
                    "timestamp":      now,
                    "x":              x,
                    "y":              y,
                    "object_type":    CLASS_NAMES[sim_class],
                    "predicted_class": sim_class,
                    "confidence":     confidence,
                }
                await websocket.send_json(event)

                # Persist simulated detection
                _save_detection(
                    db,
                    {
                        "predicted_class": sim_class,
                        "class_name":      CLASS_NAMES[sim_class],
                        "confidence":      confidence,
                        "probabilities":   [0.0] * 4,   # placeholder for simulated
                    },
                    source     = "websocket",
                    true_label = None,
                    signal_raw = None,
                )

            await asyncio.sleep(0.2)   # ~5 fps

    except WebSocketDisconnect:
        print("WebSocket client disconnected.")