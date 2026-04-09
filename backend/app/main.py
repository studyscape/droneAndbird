from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.api.routes import router
from app.db.database import create_tables


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    create_tables()
    yield
    # Shutdown (nothing to clean up)


app = FastAPI(
    title="Micro-Doppler Target Classifier API",
    description="""
## 📡 Radar-based Aerial Object Detection

This API powers the Micro-Doppler Target Classifier backend.

### Supported Object Classes
- **0** — Bird 🦅
- **1** — Drone 🚁
- **2** — Aircraft ✈️
- **3** — Stealth UAV 🛸

### How It Works
1. Upload a radar signal (`.npy` file or raw JSON array)
2. The LSTM model classifies it into one of the 4 classes
3. Results are stored in the database for analytics

### Getting Started
Run steps 1–3 from the training pipeline first to generate `model.pth` and `scaler.pkl`.
    """,
    version="1.0.0",
    contact={"name": "Astra Team"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Micro-Doppler Classifier API is running 📡"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}