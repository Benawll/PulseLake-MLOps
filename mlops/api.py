"""FastAPI scoring service for EV station fault-risk prediction with Prometheus metrics."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from mlops.features import payload_to_dataframe

PREDICTIONS_TOTAL = Counter(
    "pulselake_predictions_total",
    "Total fault-risk predictions served",
    ["risk_level", "predicted_fault"],
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "pulselake_prediction_latency_seconds",
    "Latency of /predict requests in seconds",
)
FAULT_PROBABILITY_HIST = Histogram(
    "pulselake_fault_probability",
    "Distribution of predicted fault probabilities",
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
)
API_ERRORS_TOTAL = Counter(
    "pulselake_api_errors_total",
    "Total API errors by endpoint",
    ["endpoint"],
)


class TelemetryRequest(BaseModel):
    """Input payload for EV connector fault-risk scoring."""

    station_id: str = Field(..., examples=["ST-001"])
    connector_id: int = Field(1, ge=1, le=16)
    power_kw: float = Field(..., ge=0.0, le=500.0)
    voltage_v: float = Field(..., ge=0.0, le=1000.0)
    temperature_c: float = Field(..., ge=-50.0, le=150.0)
    soc_percent: float = Field(..., ge=0.0, le=100.0)
    event_timestamp: str | None = Field(default=None)


class PredictionResponse(BaseModel):
    """Fault-risk scoring response."""

    station_id: str
    fault_probability: float
    predicted_fault: bool
    risk_level: str
    model_version: str


class ModelState:
    """In-memory model container for the FastAPI app."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_version: str = "unloaded"

    def load(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path or os.getenv("MODEL_PATH", "data/mlops/model/model.joblib"))
        if path.exists():
            self.model = joblib.load(path)
            self.model_version = path.name
        else:
            self.model = None
            self.model_version = "unloaded"


state = ModelState()


def _classify_risk(prob: float) -> str:
    if prob >= 0.7:
        return "HIGH"
    if prob >= 0.3:
        return "MEDIUM"
    return "LOW"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="PulseLake EV Fault-Risk Scoring API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and model readiness endpoint."""
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "model_version": state.model_version,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TelemetryRequest) -> PredictionResponse:
    """Score a single EV telemetry reading for fault risk."""
    if state.model is None:
        API_ERRORS_TOTAL.labels(endpoint="/predict").inc()
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")

    start = time.perf_counter()
    features = payload_to_dataframe(request.model_dump())
    features_arr = np.ascontiguousarray(features.to_numpy(dtype=np.float32))

    probs = state.model.predict_proba(features_arr)
    fault_prob = float(probs[0][1]) if probs.shape[1] > 1 else float(probs[0][0])
    fault_prob = round(max(0.0, min(1.0, fault_prob)), 4)

    predicted_fault = fault_prob >= 0.5
    risk_level = _classify_risk(fault_prob)

    elapsed = time.perf_counter() - start
    PREDICTION_LATENCY_SECONDS.observe(elapsed)
    FAULT_PROBABILITY_HIST.observe(fault_prob)
    PREDICTIONS_TOTAL.labels(
        risk_level=risk_level,
        predicted_fault=str(predicted_fault).lower(),
    ).inc()

    return PredictionResponse(
        station_id=request.station_id,
        fault_probability=fault_prob,
        predicted_fault=predicted_fault,
        risk_level=risk_level,
        model_version=state.model_version,
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
