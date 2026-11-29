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


def _sample_telemetry_for_state(
    rng: random.Random,
    health_state: str,
    drift: bool,
) -> tuple[str, float, float, float, float]:
    """Sample overlapping telemetry values for a connector health state.

    Returns ``(connector_status, power_kw, voltage_v, temperature_c, soc_percent)``.
    Normal and pre-fault distributions intentionally overlap to reflect realistic
    sensor noise, ambient thermal swings, and transient grid droop.
    """
    temp_shift = 15.0 if drift else 0.0
    voltage_shift = -35.0 if drift else 0.0
    power_scale = 0.82 if drift else 1.0

    if health_state == "FAULT":
        connector_status = "FAULT"
        power_kw = 0.0
        voltage_v = round(rng.gauss(290.0 + voltage_shift, 35.0), 2)
        temperature_c = round(rng.gauss(64.0 + temp_shift, 9.0), 2)
        soc_percent = round(rng.uniform(5.0, 90.0), 2)
    elif health_state == "PRE_FAULT":
        # Connector is still operational (CHARGING/IDLE) while showing noisy stress precursors
        connector_status = "CHARGING" if rng.random() < 0.85 else "IDLE"
        if connector_status == "CHARGING":
            power_kw = round(rng.uniform(15.0, 220.0) * power_scale, 2)
            voltage_v = round(rng.gauss(346.0 + voltage_shift, 22.0), 2)
            temperature_c = round(rng.gauss(60.0 + temp_shift, 8.5), 2)
            soc_percent = round(rng.uniform(10.0, 95.0), 2)
        else:
            power_kw = 0.0
            voltage_v = round(rng.gauss(342.0 + voltage_shift, 20.0), 2)
            temperature_c = round(rng.gauss(53.0 + temp_shift, 8.0), 2)
            soc_percent = round(rng.uniform(5.0, 95.0), 2)
    else:  # NORMAL
        connector_status = "CHARGING" if rng.random() < 0.68 else "IDLE"
        if connector_status == "CHARGING":
            power_kw = round(rng.uniform(22.0, 320.0) * power_scale, 2)
            voltage_v = round(rng.gauss(405.0 + voltage_shift, 16.0), 2)
            temperature_c = round(
                rng.gauss(37.0 + 0.02 * power_kw + temp_shift, 7.0),
                2,
            )
            soc_percent = round(rng.uniform(10.0, 95.0), 2)
        else:
            power_kw = 0.0
            voltage_v = round(rng.gauss(400.0 + voltage_shift, 13.0), 2)
            temperature_c = round(rng.gauss(25.0 + temp_shift, 5.5), 2)
            soc_percent = round(rng.uniform(0.0, 100.0), 2)

    # Clamp physical ranges for clean events (aligned with dbt assert_valid_power_and_soc)
    voltage_v = max(180.0, min(900.0, voltage_v))
    temperature_c = max(-20.0, min(95.0, temperature_c))
    return connector_status, power_kw, voltage_v, temperature_c, soc_percent


def _next_health_state(rng: random.Random, current_state: str, drift: bool) -> str:
    """Advance per-connector latent health state (NORMAL -> PRE_FAULT -> FAULT).

    Includes both false alarms (PRE_FAULT self-recovery) and abrupt unannounced
    faults (NORMAL -> FAULT) so short-term fault prediction has realistic noise.
    """
    r = rng.random()
    if current_state == "FAULT":
        return "FAULT" if r < 0.12 else "NORMAL"
    if current_state == "PRE_FAULT":
        # 80% progress to a fault at t+1; 20% self-recover without faulting
        return "FAULT" if r < 0.80 else "NORMAL"

    # NORMAL transitions
    if drift:
        p_pre_fault = 0.24
        p_sudden_fault = 0.04
    else:
        p_pre_fault = 0.046
        p_sudden_fault = 0.008

    if r < p_pre_fault:
        return "PRE_FAULT"
    if r < p_pre_fault + p_sudden_fault:
        return "FAULT"
    return "NORMAL"


def generate_clean_event(
    rng: random.Random,
    timestamp: datetime,
    drift: bool = False,
    stations: tuple[str, ...] = DEFAULT_STATIONS,
    station_id: str | None = None,
    connector_id: int | None = None,
    health_state: str | None = None,
) -> dict[str, Any]:
    """Generate a valid EV telemetry event, optionally with controlled data drift."""
    resolved_station = station_id or rng.choice(stations)
    resolved_connector = connector_id or rng.randint(1, CONNECTORS_PER_STATION)

    if health_state is None:
        fault_prob = 0.22 if drift else 0.05
        pre_fault_prob = 0.15 if drift else 0.05
        draw = rng.random()
        if draw < fault_prob:
            resolved_state = "FAULT"
        elif draw < fault_prob + pre_fault_prob:
            resolved_state = "PRE_FAULT"
        else:
            resolved_state = "NORMAL"
    else:
        resolved_state = health_state

    connector_status, power_kw, voltage_v, temperature_c, soc_percent = _sample_telemetry_for_state(
        rng=rng,
        health_state=resolved_state,
        drift=drift,
    )

    event = EVTelemetryEvent(
        event_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        station_id=resolved_station,
        connector_id=resolved_connector,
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

    # Maintain per-(station_id, connector_id) latent health state for realistic time series
    connector_states: dict[tuple[str, int], str] = {
        (station, conn): "NORMAL"
        for station in DEFAULT_STATIONS
        for conn in range(1, CONNECTORS_PER_STATION + 1)
    }

    events: list[dict[str, Any]] = []
    for idx in range(num_events):
        ts = base_ts + timedelta(milliseconds=idx * 100)
        if events and duplicate_rate > 0 and rng.random() < duplicate_rate:
            events.append(dict(rng.choice(events)))
            continue

        station_id = rng.choice(DEFAULT_STATIONS)
        connector_id = rng.randint(1, CONNECTORS_PER_STATION)
        key = (station_id, connector_id)
        current_state = connector_states[key]

        event = generate_clean_event(
            rng=rng,
            timestamp=ts,
            drift=drift,
            station_id=station_id,
            connector_id=connector_id,
            health_state=current_state,
        )
        connector_states[key] = _next_health_state(
            rng=rng,
            current_state=current_state,
            drift=drift,
        )

        if anomaly_rate > 0 and rng.random() < anomaly_rate:
            event = inject_anomaly(event, rng=rng)
        events.append(event)

    return events
