"""
Inference service — preprocessing + LSTM forward pass.
"""

import numpy as np
import torch
from typing import Union

from app.services.model_loader import get_model, get_scaler

CLASS_NAMES = ["Bird", "Drone", "Aircraft", "Stealth UAV"]


def preprocess(signal_raw: np.ndarray) -> torch.Tensor:
    """
    Normalise a raw (100, 3) signal using the fitted scaler,
    then convert to a (1, 100, 3) PyTorch tensor.
    """
    scaler = get_scaler()
    flat   = signal_raw.reshape(-1, 3)            # (300, 3) — wait, (100, 3)
    flat   = scaler.transform(flat)               # StandardScaler applied feature-wise
    scaled = flat.reshape(1, 100, 3).astype(np.float32)
    return torch.tensor(scaled)


def run_inference(signal_raw: np.ndarray) -> dict:
    """
    Full inference pipeline.

    Args:
        signal_raw: numpy array of shape (100, 3) — unscaled radar signal

    Returns:
        {
            "predicted_class": int,
            "class_name":      str,
            "confidence":      float,
            "probabilities":   [float, float, float, float],
        }
    """
    if signal_raw.shape != (100, 3):
        raise ValueError(
            f"Expected signal shape (100, 3), got {signal_raw.shape}. "
            "Provide exactly 100 timesteps × 3 features."
        )

    model, device = get_model()
    tensor = preprocess(signal_raw).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(probs.argmax())

    return {
        "predicted_class": pred_idx,
        "class_name":      CLASS_NAMES[pred_idx],
        "confidence":      float(probs[pred_idx]),
        "probabilities":   [float(p) for p in probs],
    }


def parse_signal_input(raw_input: list) -> np.ndarray:
    """
    Accepts the signal in two formats and returns a (100, 3) numpy array:
      - Flat list of 300 floats  → reshape to (100, 3)
      - Nested list (100 × 3)   → convert directly
    """
    arr = np.array(raw_input, dtype=np.float32)

    if arr.ndim == 1:
        if arr.shape[0] != 300:
            raise ValueError(f"Flat signal must have 300 values, got {arr.shape[0]}.")
        arr = arr.reshape(100, 3)

    elif arr.ndim == 2:
        if arr.shape != (100, 3):
            raise ValueError(f"Nested signal must be shape (100, 3), got {arr.shape}.")

    else:
        raise ValueError("Signal must be a flat list of 300 floats or a 100×3 nested list.")

    return arr