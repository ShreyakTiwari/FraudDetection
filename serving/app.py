from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common.config import load_config


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature payload for one transaction")


class PredictResponse(BaseModel):
    fraud_probability: float
    confidence_threshold: float
    is_fraud: bool


app = FastAPI(title="Fraud Detection API", version="1.0.0")

MODEL = None
FEATURE_COLUMNS: list[str] = []
THRESHOLD = 0.5


@app.on_event("startup")
def startup_event() -> None:
    global MODEL
    global FEATURE_COLUMNS
    global THRESHOLD

    config = load_config("configs/config.yaml")

    model_dir = Path(config["azure"]["model_path"])
    model_file = model_dir / "fraud_pipeline.joblib"
    metadata_file = model_dir / "model_metadata.json"

    if not model_file.exists():
        raise RuntimeError(f"Model file not found at {model_file}. Train the model first.")

    if not metadata_file.exists():
        raise RuntimeError(f"Model metadata not found at {metadata_file}. Train the model first.")

    MODEL = joblib.load(model_file)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    FEATURE_COLUMNS = metadata.get("feature_columns", [])
    THRESHOLD = float(config["serving"].get("confidence_threshold", 0.5))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    if not FEATURE_COLUMNS:
        raise HTTPException(status_code=500, detail="Model metadata is missing feature columns")

    row = pd.DataFrame([payload.features])

    # Ensure exact training column set and order.
    row = row.reindex(columns=FEATURE_COLUMNS)

    try:
        prob = float(MODEL.predict_proba(row)[:, 1][0])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    return PredictResponse(
        fraud_probability=prob,
        confidence_threshold=THRESHOLD,
        is_fraud=prob >= THRESHOLD,
    )
