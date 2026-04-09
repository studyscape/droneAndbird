from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, JSON
from app.db.database import Base


class Detection(Base):
    """
    Stores every classification result.

    Columns:
        id              — auto-increment primary key
        timestamp       — when the detection happened (UTC)
        predicted_class — integer class index (0-3)
        class_name      — human-readable label ("Bird", "Drone", …)
        confidence      — probability of the predicted class (0.0–1.0)
        probabilities   — JSON array of all 4 class probabilities
        source          — "dataset" | "upload" | "websocket"
        true_label      — optional ground-truth label (when known)
        signal_preview  — optional JSON: first 10 timesteps of the signal
    """
    __tablename__ = "detections"

    id              = Column(Integer, primary_key=True, index=True)
    timestamp       = Column(DateTime, default=datetime.utcnow, index=True)
    predicted_class = Column(Integer, nullable=False)
    class_name      = Column(String(50), nullable=False)
    confidence      = Column(Float, nullable=False)
    probabilities   = Column(JSON, nullable=False)      # [p0, p1, p2, p3]
    source          = Column(String(50), default="upload")
    true_label      = Column(Integer, nullable=True)    # None if unknown
    signal_preview  = Column(JSON, nullable=True)       # first 10 rows of signal


class SystemConfig(Base):
    """
    Key-value store for system-wide settings.
    Only one row ever exists (id=1). Upserted on save.
    """
    __tablename__ = "system_config"

    id                  = Column(Integer, primary_key=True, default=1)
    scan_mode           = Column(String(20), default="manual")   # "auto" | "manual"
    detection_threshold = Column(Float, default=0.85)            # min confidence to accept
    radar_sensitivity   = Column(Float, default=0.75)            # 0.0–1.0
    updated_at          = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)