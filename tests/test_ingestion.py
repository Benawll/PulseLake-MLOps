"""Unit tests for EV telemetry ingestion generator and JSONL producer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingestion.producer import produce_telemetry
from ingestion.schema import VALID_STATUSES, generate_event_batch


def test_generate_normal_batch_is_reproducible() -> None:
    batch_a = generate_event_batch(num_events=50, mode="normal", seed=123)
    batch_b = generate_event_batch(num_events=50, mode="normal", seed=123)

    assert len(batch_a) == 50
    assert batch_a == batch_b
    for row in batch_a:
        assert row["station_id"] is not None
        assert 0.0 <= row["power_kw"] <= 500.0
        assert 0.0 <= row["soc_percent"] <= 100.0
        assert row["connector_status"] in VALID_STATUSES


def test_generate_anomaly_mode_injects_corruptions_and_duplicates() -> None:
    batch = generate_event_batch(
        num_events=500,
        mode="anomaly",
        anomaly_rate=0.10,
        duplicate_rate=0.05,
        seed=7,
    )
    assert len(batch) == 500
    unique_ids = {row["event_id"] for row in batch}
    assert len(unique_ids) < 500  # duplicates present

    invalid_rows = [
        row
        for row in batch
        if row["station_id"] is None
        or row["power_kw"] is None
        or row["power_kw"] < 0
        or row["power_kw"] > 500
        or row["soc_percent"] < 0
        or row["soc_percent"] > 100
        or row["temperature_c"] > 110
        or row["connector_status"] not in VALID_STATUSES
    ]
    assert len(invalid_rows) > 0


def test_generate_drift_mode_shifts_temperature_and_fault_rate() -> None:
    normal = generate_event_batch(num_events=1000, mode="normal", seed=42)
    drifted = generate_event_batch(num_events=1000, mode="drift", seed=42)

    avg_temp_normal = sum(r["temperature_c"] for r in normal) / len(normal)
    avg_temp_drift = sum(r["temperature_c"] for r in drifted) / len(drifted)
    fault_rate_normal = sum(1 for r in normal if r["connector_status"] == "FAULT") / len(normal)
    fault_rate_drift = sum(1 for r in drifted if r["connector_status"] == "FAULT") / len(drifted)

    assert avg_temp_drift > avg_temp_normal + 10.0
    assert fault_rate_drift > fault_rate_normal + 0.10


def test_produce_telemetry_jsonl_sink(tmp_path: Path) -> None:
    out_file = tmp_path / "events.jsonl"
    stats = produce_telemetry(
        num_events=100,
        mode="normal",
        sink="jsonl",
        output_path=out_file,
        seed=99,
    )
    assert stats.total_events == 100
    assert stats.throughput_eps > 0
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 100
    parsed = json.loads(lines[0])
    assert "event_id" in parsed


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported mode"):
        generate_event_batch(num_events=10, mode="unknown")
