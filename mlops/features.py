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

TARGET_COLUMN = "next_event_fault"


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic ML features from Silver EV telemetry rows."""
    out = pd.DataFrame(index=df.index)

    out["power_kw"] = pd.to_numeric(df["power_kw"], errors="coerce").fillna(0.0)
    out["voltage_v"] = pd.to_numeric(df["voltage_v"], errors="coerce").fillna(400.0)
    out["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce").fillna(25.0)
    out["soc_percent"] = pd.to_numeric(df["soc_percent"], errors="coerce").fillna(50.0)
    out["connector_id"] = pd.to_numeric(df["connector_id"], errors="coerce").fillna(1).astype(int)

    if "event_timestamp" in df.columns:
        ts = pd.to_datetime(df["event_timestamp"], format="ISO8601", utc=True, errors="coerce")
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


def _compute_next_status(df: pd.DataFrame) -> pd.Series:
    """Return each row's next ``connector_status`` within ``(station_id, connector_id)``."""
    work = pd.DataFrame(
        {
            "_orig_pos": range(len(df)),
            "station_id": df["station_id"].astype(str),
            "connector_id": pd.to_numeric(df["connector_id"], errors="coerce").fillna(1),
            "event_timestamp": pd.to_datetime(
                df["event_timestamp"], format="ISO8601", utc=True, errors="coerce"
            ),
            "connector_status": df["connector_status"].astype(str).str.upper(),
        },
        index=df.index,
    )
    ordered = work.sort_values(["event_timestamp", "_orig_pos"], kind="mergesort")
    next_status = ordered.groupby(["station_id", "connector_id"], sort=False)[
        "connector_status"
    ].shift(-1)
    return next_status.reindex(df.index)


def extract_target(df: pd.DataFrame) -> pd.Series:
    """Extract binary short-term fault target (1 = FAULT on next event t+1 for connector)."""
    required = {"station_id", "connector_id", "event_timestamp", "connector_status"}
    if required.issubset(df.columns):
        next_status = _compute_next_status(df)
        return (next_status == "FAULT").fillna(False).astype(int)
    return (df["connector_status"].astype(str).str.upper() == "FAULT").astype(int)


def build_supervised_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build chronologically ordered features and t+1 fault target for operational events.

    Excludes rows that are already in ``FAULT`` state at time ``t`` and the final
    event per ``(station_id, connector_id)`` where ``t+1`` is unobserved, preventing
    instantaneous-state target leakage.
    """
    ordered = df.copy()
    ordered["_ts"] = pd.to_datetime(
        ordered["event_timestamp"], format="ISO8601", utc=True, errors="coerce"
    )
    ordered["_orig_pos"] = range(len(ordered))
    ordered = ordered.sort_values(["_ts", "_orig_pos"], kind="mergesort")

    status_upper = ordered["connector_status"].astype(str).str.upper()
    ordered["_next_status"] = status_upper.groupby(
        [
            ordered["station_id"].astype(str),
            pd.to_numeric(ordered["connector_id"], errors="coerce").fillna(1),
        ],
        sort=False,
    ).shift(-1)

    # Keep only active (non-FAULT) observations with a known t+1 outcome
    valid_mask = (status_upper != "FAULT") & ordered["_next_status"].notna()
    supervised = ordered.loc[valid_mask]

    X = extract_features(supervised).reset_index(drop=True)
    y = (supervised["_next_status"] == "FAULT").astype(int).reset_index(drop=True)
    timestamps = supervised["_ts"].reset_index(drop=True)
    return X, y, timestamps


def payload_to_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a single API request dictionary to a 1-row feature DataFrame."""
    raw = pd.DataFrame([payload])
    return extract_features(raw)
