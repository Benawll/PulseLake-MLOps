"""Evidently AI data drift detection job for PulseLake EV telemetry."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mlops.features import DRIFT_COLUMNS


@dataclass(slots=True)
class DriftSummary:
    """Structured summary extracted from an Evidently DataDriftPreset report."""

    reference_rows: int
    current_rows: int
    dataset_drift: bool
    drift_share: float
    number_of_columns: int
    number_of_drifted_columns: int
    drifted_columns: list[str]
    html_report_path: str
    json_summary_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_telemetry_dataframe(source_path: str | Path) -> pd.DataFrame:
    """Load telemetry from a Parquet file/directory or a JSONL file."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry source does not exist: {path}")

    if path.is_file() and path.suffix.lower() == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_parquet(path)

    missing = [col for col in DRIFT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required drift columns {missing} in {path}")

    return df[DRIFT_COLUMNS].dropna().reset_index(drop=True)


def detect_data_drift(
    reference_path: str | Path,
    current_path: str | Path,
    output_dir: str | Path = "data/mlops/reports",
) -> DriftSummary:
    """Run Evidently DataDriftPreset and save HTML + JSON summary reports."""
    ref_df = load_telemetry_dataframe(reference_path)
    cur_df = load_telemetry_dataframe(current_path)

    if len(ref_df) < 10 or len(cur_df) < 10:
        raise ValueError(
            f"Need at least 10 rows in reference ({len(ref_df)}) and current ({len(cur_df)})."
        )

    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "drift_report.html"
    json_path = out_dir / "drift_summary.json"

    report.save_html(str(html_path))
    raw = report.as_dict()

    dataset_result = raw["metrics"][0]["result"]
    table_result = raw["metrics"][1]["result"]
    drift_by_col = table_result.get("drift_by_columns", {})
    drifted_columns = sorted(
        col for col, details in drift_by_col.items() if details.get("drift_detected")
    )

    summary = DriftSummary(
        reference_rows=len(ref_df),
        current_rows=len(cur_df),
        dataset_drift=bool(dataset_result.get("dataset_drift", False)),
        drift_share=round(float(dataset_result.get("share_of_drifted_columns", 0.0)), 4),
        number_of_columns=int(dataset_result.get("number_of_columns", len(DRIFT_COLUMNS))),
        number_of_drifted_columns=int(dataset_result.get("number_of_drifted_columns", 0)),
        drifted_columns=drifted_columns,
        html_report_path=str(html_path),
        json_summary_path=str(json_path),
    )
    json_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PulseLake Evidently AI Data Drift Detector")
    parser.add_argument(
        "--reference",
        default="data/lakehouse/silver",
        help="Reference dataset (Parquet dir or JSONL)",
    )
    parser.add_argument(
        "--current",
        required=True,
        help="Current dataset to check for drift (Parquet dir or JSONL)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/mlops/reports",
        help="Output directory for HTML & JSON reports",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 if dataset drift is detected",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = detect_data_drift(
        reference_path=args.reference,
        current_path=args.current,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    if args.fail_on_drift and summary.dataset_drift:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
