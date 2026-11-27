"""EV charging station telemetry schema and realistic event generation."""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

VALID_STATUSES: tuple[str, ...] = ("CHARGING", "IDLE", "FAULT")
DEFAULT_STATIONS: tuple[str, ...] = tuple(f"ST-{i:03d}" for i in range(1, 21))
CONNECTORS_PER_STATION: int = 4

ANOMALY_TYPES: tuple[str, ...] = (
    "null_station_id",
    "null_power_kw",
    "negative_power",
    "excessive_power",
    "invalid_soc",
    "invalid_status",
    "excessive_temp",
)


@dataclass(slots=True)
class EVTelemetryEvent:
    """Single EV charging connector telemetry reading."""

    event_id: str
    station_id: str | None
    connector_id: int
    event_timestamp: str
    power_kw: float | None
    voltage_v: float
    temperature_c: float
    soc_percent: float
    connector_status: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize event to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize event to a JSON string."""
        return json.dumps(self.to_dict())


def generate_clean_event(
    rng: random.Random,
    timestamp: datetime,
    drift: bool = False,
    stations: tuple[str, ...] = DEFAULT_STATIONS,
) -> dict[str, Any]:
    """Generate a valid EV telemetry event, optionally with controlled data drift."""
    station_id = rng.choice(stations)
    connector_id = rng.randint(1, CONNECTORS_PER_STATION)

    # Drift scenario: higher fault rate, elevated temperature, lower voltage
    if drift:
        status_weights = (0.50, 0.25, 0.25)
        temp_shift = 15.0
        voltage_shift = -35.0
        power_scale = 0.82
    else:
        status_weights = (0.65, 0.30, 0.05)
        temp_shift = 0.0
        voltage_shift = 0.0
        power_scale = 1.0

    connector_status = rng.choices(VALID_STATUSES, weights=status_weights, k=1)[0]

    if connector_status == "CHARGING":
        power_kw = round(rng.uniform(22.0, 320.0) * power_scale, 2)
        voltage_v = round(rng.gauss(410.0 + voltage_shift, 12.0), 2)
        temperature_c = round(rng.gauss(38.0 + temp_shift, 5.0), 2)
        soc_percent = round(rng.uniform(10.0, 95.0), 2)
    elif connector_status == "IDLE":
        power_kw = 0.0
        voltage_v = round(rng.gauss(400.0 + voltage_shift, 5.0), 2)
        temperature_c = round(rng.gauss(24.0 + temp_shift, 3.0), 2)
        soc_percent = round(rng.uniform(0.0, 100.0), 2)
    else:  # FAULT
        power_kw = 0.0
        voltage_v = round(rng.uniform(180.0, 320.0), 2)
        temperature_c = round(rng.gauss(62.0 + temp_shift, 6.0), 2)
        soc_percent = round(rng.uniform(5.0, 90.0), 2)

    # Clamp physical ranges for clean events
    voltage_v = max(100.0, min(900.0, voltage_v))
    temperature_c = max(-20.0, min(95.0, temperature_c))

    event = EVTelemetryEvent(
        event_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        station_id=station_id,
        connector_id=connector_id,
        event_timestamp=timestamp.astimezone(timezone.utc).isoformat(),
        power_kw=power_kw,
        voltage_v=voltage_v,
        temperature_c=temperature_c,
        soc_percent=soc_percent,
        connector_status=connector_status,
    )
    return event.to_dict()


def inject_anomaly(event: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Mutate a copy of an event dictionary with a controlled data quality anomaly."""
    corrupted = dict(event)
    anomaly = rng.choice(ANOMALY_TYPES)

    if anomaly == "null_station_id":
        corrupted["station_id"] = None
    elif anomaly == "null_power_kw":
        corrupted["power_kw"] = None
    elif anomaly == "negative_power":
        corrupted["power_kw"] = round(rng.uniform(-150.0, -1.0), 2)
    elif anomaly == "excessive_power":
        corrupted["power_kw"] = round(rng.uniform(550.0, 1200.0), 2)
    elif anomaly == "invalid_soc":
        corrupted["soc_percent"] = round(rng.choice([-15.0, 118.5, 150.0]), 2)
    elif anomaly == "invalid_status":
        corrupted["connector_status"] = "UNKNOWN_STATE"
    elif anomaly == "excessive_temp":
        corrupted["temperature_c"] = round(rng.uniform(130.0, 220.0), 2)

    return corrupted


def generate_event_batch(
    num_events: int,
    mode: str = "normal",
    anomaly_rate: float = 0.0,
    duplicate_rate: float = 0.0,
    seed: int = 42,
    start_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Generate a reproducible batch of EV telemetry events.

    Args:
        num_events: Total number of events to produce (including duplicates/anomalies).
        mode: One of ``normal``, ``anomaly``, or ``drift``.
        anomaly_rate: Fraction of events to corrupt (defaults to 0.05 in ``anomaly`` mode).
        duplicate_rate: Fraction of events to duplicate (defaults to 0.02 in ``anomaly`` mode).
        seed: Random seed for reproducibility.
        start_time: Base UTC timestamp; events advance by 1 second per 10 events.
    """
    if mode not in {"normal", "anomaly", "drift"}:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'normal', 'anomaly', or 'drift'.")

    if mode == "anomaly":
        anomaly_rate = anomaly_rate if anomaly_rate > 0 else 0.05
        duplicate_rate = duplicate_rate if duplicate_rate > 0 else 0.02

    rng = random.Random(seed)
    base_ts = start_time or datetime(2026, 11, 1, 8, 0, 0, tzinfo=timezone.utc)
    drift = mode == "drift"

    events: list[dict[str, Any]] = []
    for idx in range(num_events):
        ts = base_ts + timedelta(seconds=idx // 10)
        if events and duplicate_rate > 0 and rng.random() < duplicate_rate:
            events.append(dict(rng.choice(events)))
            continue

        event = generate_clean_event(rng=rng, timestamp=ts, drift=drift)
        if anomaly_rate > 0 and rng.random() < anomaly_rate:
            event = inject_anomaly(event, rng=rng)
        events.append(event)

    return events
