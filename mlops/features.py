"""Shared feature engineering for PulseLake EV fault-risk modeling."""

from __future__ import annotations

from typing import Any

import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "power_kw",
    "voltage_v",
    "temperature_c",
    "soc_percent",
    "connector_id",
    "hour_of_day",
    "temp_voltage_ratio",
]

DRIFT_COLUMNS: list[str] = [
    "power_kw",
    "voltage_v",
    "temperature_c",
    "soc_percent",
    "connector_status",
]

TARGET_COLUMN = "is_fault"


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic ML features from Silver EV telemetry rows."""
    out = pd.DataFrame(index=df.index)

    out["power_kw"] = pd.to_numeric(df["power_kw"], errors="coerce").fillna(0.0)
    out["voltage_v"] = pd.to_numeric(df["voltage_v"], errors="coerce").fillna(400.0)
    out["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce").fillna(25.0)
    out["soc_percent"] = pd.to_numeric(df["soc_percent"], errors="coerce").fillna(50.0)
    out["connector_id"] = pd.to_numeric(df["connector_id"], errors="coerce").fillna(1).astype(int)

    if "event_timestamp" in df.columns:
        ts = pd.to_datetime(df["event_timestamp"], utc=True, errors="coerce")
        out["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
    elif "hour_of_day" in df.columns:
        out["hour_of_day"] = (
            pd.to_numeric(df["hour_of_day"], errors="coerce").fillna(12).astype(int)
        )
    else:
        out["hour_of_day"] = 12

    safe_voltage = out["voltage_v"].clip(lower=1.0)
    out["temp_voltage_ratio"] = (out["temperature_c"] / safe_voltage).round(6)
    return out[FEATURE_COLUMNS]


def extract_target(df: pd.DataFrame) -> pd.Series:
    """Extract binary fault target (1 = FAULT, 0 = CHARGING/IDLE)."""
    return (df["connector_status"].astype(str).str.upper() == "FAULT").astype(int)


def payload_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a single API request dictionary to a 1-row feature DataFrame."""
    raw = pd.DataFrame([payload])
    return extract_features(raw)
