from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


# ── Detection schemas ──────────────────────────────────────────────────────────

class DetectionResponse(BaseModel):
    """Returned after a successful classification."""
    id:              int
    timestamp:       datetime
    predicted_class: int                   = Field(..., ge=0, le=3)
    class_name:      str
    confidence:      float                 = Field(..., ge=0.0, le=1.0)
    probabilities:   List[float]           = Field(..., min_length=4, max_length=4)
    source:          str
    true_label:      Optional[int]         = None
    is_correct:      Optional[bool]        = None   # None when true_label is unknown

    model_config = {"from_attributes": True}


class DetectionListResponse(BaseModel):
    total:      int
    detections: List[DetectionResponse]


class RawSignalRequest(BaseModel):
    """
    Send a raw (100, 3) signal as a flat or nested JSON array.

    Flat example (300 floats):
        { "signal": [0.1, 0.2, … (300 values)] }

    Nested example (100 rows × 3 cols):
        { "signal": [[0.1, 0.2, 0.3], … (100 rows)] }
    """
    signal:      List                      = Field(..., description="(100, 3) radar signal — flat (300 floats) or nested (100×3)")
    true_label:  Optional[int]             = Field(None, ge=0, le=3, description="Optional ground-truth class (0–3)")
    source:      Optional[str]             = Field("api", description="Origin of the signal: 'api', 'dataset', 'websocket'")


# ── Stats schemas ──────────────────────────────────────────────────────────────

class TimeSeriesPoint(BaseModel):
    time:   str
    drones: int
    birds:  int


class StatsResponse(BaseModel):
    total:         int
    drones:        int
    birds:         int
    aircraft:      int
    stealth_uav:   int
    avg_confidence: float
    accuracy:      Optional[float] = None   # only when true labels exist
    time_series:   List[TimeSeriesPoint]


# ── Settings schemas ───────────────────────────────────────────────────────────

class SettingsResponse(BaseModel):
    scan_mode:           str
    detection_threshold: float
    radar_sensitivity:   float
    updated_at:          Optional[datetime] = None

    model_config = {"from_attributes": True}


class SettingsUpdate(BaseModel):
    scan_mode:           Optional[str]   = Field(None, pattern="^(auto|manual)$")
    detection_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    radar_sensitivity:   Optional[float] = Field(None, ge=0.0, le=1.0)


# ── Scan-mode shortcut ─────────────────────────────────────────────────────────

class ScanModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(auto|manual)$", description="'auto' or 'manual'")


# ── WebSocket radar event ──────────────────────────────────────────────────────

class RadarEvent(BaseModel):
    """Schema for data pushed over the WebSocket radar stream."""
    event_type:     str            # "detection" | "sweep" | "heartbeat"
    timestamp:      datetime
    x:              Optional[float] = None
    y:              Optional[float] = None
    object_type:    Optional[str]  = None
    confidence:     Optional[float] = None
    predicted_class: Optional[int] = None