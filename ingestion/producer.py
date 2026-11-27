"""Kafka/Redpanda and local JSONL producer for EV charging telemetry."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingestion.schema import generate_event_batch


@dataclass(slots=True)
class ProduceStats:
    """Summary metrics for a telemetry production run."""

    mode: str
    sink: str
    total_events: int
    duration_sec: float
    throughput_eps: float
    output_target: str


def _write_jsonl(events: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event) + "\n")


def _write_kafka(
    events: list[dict[str, Any]],
    brokers: str,
    topic: str,
    batch_size: int = 5000,
) -> int:
    from confluent_kafka import Producer

    producer = Producer(
        {
            "bootstrap.servers": brokers,
            "compression.type": "lz4",
            "linger.ms": 10,
            "batch.num.messages": batch_size,
        }
    )

    delivery_errors: list[str] = []

    def _on_delivery(err: Any, _msg: Any) -> None:
        if err is not None:
            delivery_errors.append(str(err))

    for idx, event in enumerate(events, start=1):
        key = (event.get("station_id") or "unknown").encode("utf-8")
        payload = json.dumps(event).encode("utf-8")
        producer.produce(topic=topic, key=key, value=payload, callback=_on_delivery)
        if idx % batch_size == 0:
            producer.poll(0)

    remaining = producer.flush(timeout=30.0)
    if remaining > 0:
        raise RuntimeError(f"Kafka flush timed out with {remaining} undelivered messages.")
    if delivery_errors:
        raise RuntimeError(
            f"Kafka delivery failed for {len(delivery_errors)} messages: {delivery_errors[0]}"
        )

    return len(events)


def produce_telemetry(
    num_events: int = 10_000,
    mode: str = "normal",
    sink: str = "kafka",
    brokers: str | None = None,
    topic: str | None = None,
    output_path: str | Path = "data/bronze/ev_telemetry.jsonl",
    anomaly_rate: float = 0.0,
    duplicate_rate: float = 0.0,
    seed: int = 42,
    batch_size: int = 5000,
) -> ProduceStats:
    """Generate and publish EV telemetry events to Redpanda/Kafka or a local JSONL file."""
    brokers = brokers or os.getenv("REDPANDA_BROKERS", "localhost:19092")
    topic = topic or os.getenv("KAFKA_TOPIC", "ev_telemetry")

    t0 = time.perf_counter()
    events = generate_event_batch(
        num_events=num_events,
        mode=mode,
        anomaly_rate=anomaly_rate,
        duplicate_rate=duplicate_rate,
        seed=seed,
    )

    if sink == "jsonl":
        target_path = Path(output_path)
        _write_jsonl(events, target_path)
        output_target = str(target_path)
    elif sink == "kafka":
        _write_kafka(events, brokers=brokers, topic=topic, batch_size=batch_size)
        output_target = f"kafka://{brokers}/{topic}"
    else:
        raise ValueError(f"Unsupported sink: {sink!r}. Expected 'kafka' or 'jsonl'.")

    duration = max(time.perf_counter() - t0, 1e-6)
    return ProduceStats(
        mode=mode,
        sink=sink,
        total_events=len(events),
        duration_sec=round(duration, 3),
        throughput_eps=round(len(events) / duration, 1),
        output_target=output_target,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PulseLake EV Telemetry Producer")
    parser.add_argument("--num-events", type=int, default=10_000, help="Number of events to emit")
    parser.add_argument(
        "--mode",
        choices=["normal", "anomaly", "drift"],
        default="normal",
        help="Generation mode",
    )
    parser.add_argument(
        "--sink",
        choices=["kafka", "jsonl"],
        default="kafka",
        help="Destination sink",
    )
    parser.add_argument("--brokers", default=None, help="Kafka/Redpanda bootstrap servers")
    parser.add_argument("--topic", default=None, help="Kafka topic name")
    parser.add_argument(
        "--output",
        default="data/bronze/ev_telemetry.jsonl",
        help="Output JSONL path when --sink=jsonl",
    )
    parser.add_argument("--anomaly-rate", type=float, default=0.0, help="Override anomaly rate")
    parser.add_argument("--duplicate-rate", type=float, default=0.0, help="Override duplicate rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    stats = produce_telemetry(
        num_events=args.num_events,
        mode=args.mode,
        sink=args.sink,
        brokers=args.brokers,
        topic=args.topic,
        output_path=args.output,
        anomaly_rate=args.anomaly_rate,
        duplicate_rate=args.duplicate_rate,
        seed=args.seed,
    )
    print(
        f"[producer] mode={stats.mode} sink={stats.sink} events={stats.total_events} "
        f"duration={stats.duration_sec}s throughput={stats.throughput_eps} events/s "
        f"target={stats.output_target}"
    )


if __name__ == "__main__":
    main()
