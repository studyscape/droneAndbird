"""
Model loader — loads model.pth and scaler.pkl once and caches them.

WHAT YOU NEED FROM YOUR END:
--------------------------------------------------------------
Place these two files inside  backend/app/model/
    - model.pth     (output of 03_train.py)
    - scaler.pkl    (output of 03_train.py)

The loader will raise a clear error if either file is missing.
--------------------------------------------------------------
"""

import os
import pickle
import torch
from functools import lru_cache
from sklearn.preprocessing import StandardScaler

from app.models.lstm import MicroDopplerLSTM

# Resolve path relative to this file so it works from any working directory
_BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(_BASE_DIR, "model", "model.pth")
SCALER_PATH = os.path.join(_BASE_DIR, "model", "scaler.pkl")


@lru_cache(maxsize=1)
def get_model() -> tuple[MicroDopplerLSTM, torch.device]:
    """
    Loads the LSTM weights from disk and returns (model, device).
    The result is cached — subsequent calls return the same objects.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"model.pth not found at {MODEL_PATH}\n"
            "Run 03_train.py first, then copy model.pth into backend/app/model/"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = MicroDopplerLSTM().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    print(f"✅ LSTM model loaded from {MODEL_PATH} (device: {device})")
    return model, device


@lru_cache(maxsize=1)
def get_scaler() -> StandardScaler:
    """
    Loads the fitted StandardScaler from disk.
    The result is cached — subsequent calls return the same object.
    """
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"scaler.pkl not found at {SCALER_PATH}\n"
            "Run 03_train.py first, then copy scaler.pkl into backend/app/model/"
        )

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    print(f"✅ Scaler loaded from {SCALER_PATH}")
    return scaler