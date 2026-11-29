"""Unit and integration tests for PulseLake MLOps (LightGBM, MLflow, FastAPI, Evidently)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from ingestion.schema import generate_event_batch
from mlops.api import app, state
from mlops.drift import detect_data_drift
from mlops.features import (
    FEATURE_COLUMNS,
    build_supervised_dataset,
    extract_features,
    extract_target,
)


def _build_clean_df(num_events: int = 300, mode: str = "normal", seed: int = 42) -> pd.DataFrame:
    events = generate_event_batch(num_events=num_events, mode=mode, seed=seed)
    return pd.DataFrame(events)


def test_feature_extraction_and_target() -> None:
    df = _build_clean_df(num_events=200, mode="normal", seed=7)
    X = extract_features(df)
    y = extract_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 200
    assert not X.isna().any().any()
    assert set(y.unique()).issubset({0, 1})

    X_sup, y_sup, timestamps = build_supervised_dataset(df)
    assert len(X_sup) == len(y_sup) == len(timestamps)
    assert len(X_sup) < len(df)
    assert timestamps.is_monotonic_increasing
    assert set(y_sup.unique()).issubset({0, 1})


def test_train_and_scoring_api(tmp_path: Path) -> None:
    silver_dir = tmp_path / "silver"
    silver_dir.mkdir(parents=True)
    df = _build_clean_df(num_events=2000, mode="normal", seed=42)
    df.to_parquet(silver_dir / "part-000.parquet", index=False)

    model_dir = tmp_path / "model"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops.train",
            "--silver-dir",
            str(silver_dir),
            "--output-dir",
            str(model_dir),
            "--tracking-uri",
            tracking_uri,
            "--n-estimators",
            "60",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout)

    assert Path(result["model_path"]).exists()
    assert (model_dir / "metadata.json").exists()
    assert result["run_id"]
    assert result["accuracy"] >= 0.80
    assert result["roc_auc"] is not None
    assert result["pr_auc"] is not None

    state.load(result["model_path"])
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    # High-risk pre-fault reading (low voltage, high temperature)
    fault_payload = {
        "station_id": "ST-001",
        "connector_id": 2,
        "power_kw": 95.0,
        "voltage_v": 310.0,
        "temperature_c": 72.0,
        "soc_percent": 45.0,
    }
    pred_resp = client.post("/predict", json=fault_payload)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert 0.0 <= body["fault_probability"] <= 1.0
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["predicted_fault"] is True

    # Healthy nominal charging reading
    healthy_payload = {
        "station_id": "ST-001",
        "connector_id": 2,
        "power_kw": 150.0,
        "voltage_v": 408.0,
        "temperature_c": 36.0,
        "soc_percent": 50.0,
    }
    healthy_resp = client.post("/predict", json=healthy_payload)
    assert healthy_resp.status_code == 200
    assert healthy_resp.json()["predicted_fault"] is False

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "pulselake_predictions_total" in metrics_resp.text
    assert "pulselake_prediction_latency_seconds" in metrics_resp.text


def test_evidently_detects_controlled_drift(tmp_path: Path) -> None:
    ref_path = tmp_path / "reference.parquet"
    cur_path = tmp_path / "current_drift.jsonl"
    reports_dir = tmp_path / "reports"

    ref_df = _build_clean_df(num_events=400, mode="normal", seed=10)
    ref_df.to_parquet(ref_path, index=False)

    cur_df = _build_clean_df(num_events=400, mode="drift", seed=99)
    cur_df.to_json(cur_path, orient="records", lines=True)

    summary = detect_data_drift(
        reference_path=ref_path,
        current_path=cur_path,
        output_dir=reports_dir,
    )

    assert summary.dataset_drift is True
    assert summary.number_of_drifted_columns >= 1
    assert len(summary.drifted_columns) >= 1
    assert Path(summary.html_report_path).exists()
    assert Path(summary.json_summary_path).exists()
