"""Unit tests for PySpark Medallion pipeline and Pandera quality quarantine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from ingestion.producer import produce_telemetry
from spark.medallion_job import (
    RAW_TELEMETRY_SCHEMA,
    build_gold_ml_features,
    build_gold_station_hourly_kpis,
    create_spark_session,
    run_medallion_pipeline,
    transform_bronze_to_silver,
)
from spark.quality import validate_pandas_with_pandera


@pytest.fixture(scope="module")
def spark() -> SparkSession:
    session = create_spark_session(app_name="PulseLake-Test")
    yield session
    session.stop()


def test_pandera_schema_splits_valid_and_invalid_rows() -> None:
    pdf = pd.DataFrame(
        [
            {
                "event_id": "e1",
                "station_id": "ST-001",
                "connector_id": 1,
                "event_timestamp": "2026-11-01T08:00:00+00:00",
                "power_kw": 150.0,
                "voltage_v": 400.0,
                "temperature_c": 35.0,
                "soc_percent": 55.0,
                "connector_status": "CHARGING",
            },
            {
                "event_id": "e2",
                "station_id": "ST-002",
                "connector_id": 2,
                "event_timestamp": "2026-11-01T08:01:00+00:00",
                "power_kw": -25.0,  # invalid negative power
                "voltage_v": 400.0,
                "temperature_c": 35.0,
                "soc_percent": 130.0,  # invalid soc > 100
                "connector_status": "BAD_STATUS",
            },
        ]
    )
    valid_df, invalid_df = validate_pandas_with_pandera(pdf)
    assert len(valid_df) == 1
    assert valid_df.iloc[0]["event_id"] == "e1"
    assert len(invalid_df) == 1
    assert invalid_df.iloc[0]["event_id"] == "e2"


def test_transform_bronze_to_silver_dedups_and_quarantines(spark: SparkSession) -> None:
    rows = [
        ("e1", "ST-001", 1, "2026-11-01T08:00:00+00:00", 120.0, 400.0, 35.0, 50.0, "CHARGING"),
        ("e1", "ST-001", 1, "2026-11-01T08:00:00+00:00", 120.0, 400.0, 35.0, 50.0, "CHARGING"),
        ("e2", "ST-002", 2, "2026-11-01T08:05:00+00:00", 0.0, 400.0, 25.0, 80.0, "IDLE"),
        ("e3", None, 1, "2026-11-01T08:10:00+00:00", 100.0, 400.0, 30.0, 40.0, "CHARGING"),
        ("e4", "ST-003", 3, "2026-11-01T08:15:00+00:00", 900.0, 400.0, 180.0, 120.0, "UNKNOWN"),
    ]
    bronze_df = spark.createDataFrame(rows, schema=RAW_TELEMETRY_SCHEMA).withColumn(
        "_ingested_at", F.current_timestamp()
    )

    silver_df, quarantine_df, dups_dropped = transform_bronze_to_silver(bronze_df)

    assert dups_dropped == 1
    assert silver_df.count() == 2
    assert quarantine_df.count() == 2

    reasons = {r["event_id"]: r["quarantine_reason"] for r in quarantine_df.collect()}
    assert "null_or_empty_station_id" in reasons["e3"]
    assert "invalid_power_kw" in reasons["e4"]
    assert "invalid_temperature_c" in reasons["e4"]
    assert "invalid_soc_percent" in reasons["e4"]
    assert "invalid_connector_status" in reasons["e4"]

    gold_kpis = build_gold_station_hourly_kpis(silver_df)
    assert gold_kpis.count() == 2

    gold_ml = build_gold_ml_features(silver_df)
    assert gold_ml.count() == 2
    assert "is_fault" in gold_ml.columns


def test_end_to_end_medallion_file_pipeline(spark: SparkSession, tmp_path: Path) -> None:
    jsonl_path = tmp_path / "bronze.jsonl"
    lakehouse_dir = tmp_path / "lakehouse"

    produce_telemetry(
        num_events=200,
        mode="anomaly",
        anomaly_rate=0.10,
        duplicate_rate=0.05,
        sink="jsonl",
        output_path=jsonl_path,
        seed=42,
    )

    metrics = run_medallion_pipeline(
        spark=spark,
        source="file",
        input_path=str(jsonl_path),
        output_base=str(lakehouse_dir),
    )

    assert metrics.bronze_count == 200
    assert metrics.duplicates_dropped > 0
    assert metrics.quarantine_count > 0
    assert metrics.silver_count + metrics.quarantine_count + metrics.duplicates_dropped == 200
    assert metrics.gold_kpi_count > 0
    assert (lakehouse_dir / "silver" / "ev_telemetry_events").exists()
    assert (lakehouse_dir / "quarantine" / "ev_telemetry").exists()
    assert (lakehouse_dir / "gold" / "station_hourly_kpis").exists()
    assert (lakehouse_dir / "gold" / "ml_features").exists()
