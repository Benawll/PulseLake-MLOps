"""LightGBM training pipeline with MLflow tracking and Model Registry."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mlops.features import FEATURE_COLUMNS, TARGET_COLUMN, build_supervised_dataset

DEFAULT_EXPERIMENT_NAME = "pulselake-ev-fault-risk"
DEFAULT_REGISTERED_MODEL_NAME = "pulselake-ev-fault-risk"


@dataclass(slots=True)
class TrainResult:
    """Summary metrics and artifact paths from a training run."""

    run_id: str
    model_path: str
    tracking_uri: str
    num_train_rows: int
    num_test_rows: int
    fault_rate: float
    accuracy: float
    f1: float
    precision: float
    recall: float
    roc_auc: float | None
    pr_auc: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_silver_dataframe(silver_dir: str | Path) -> pd.DataFrame:
    """Load Silver Parquet dataset (supports Hive-partitioned directories)."""
    path = Path(silver_dir)
    if not path.exists():
        raise FileNotFoundError(f"Silver dataset path does not exist: {path}")
    return pd.read_parquet(path)


def train_fault_model(
    silver_dir: str | Path = "data/lakehouse/silver",
    output_dir: str | Path = "data/mlops/model",
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str | None = DEFAULT_REGISTERED_MODEL_NAME,
    n_estimators: int = 120,
    learning_rate: float = 0.08,
    max_depth: int = 5,
    test_size: float = 0.2,
    seed: int = 42,
) -> TrainResult:
    """Train a LightGBM short-term fault-risk classifier and log run + model to MLflow."""
    df = load_silver_dataframe(silver_dir)
    if len(df) < 10:
        raise ValueError(f"Need at least 10 Silver rows to train, got {len(df)}.")

    X, y, timestamps = build_supervised_dataset(df)
    if len(X) < 10:
        raise ValueError(f"Need at least 10 supervised rows to train, got {len(X)}.")

    # Strict chronological 80/20 split on event_timestamp to prevent temporal leakage
    split_idx = int(len(X) * (1.0 - test_size))
    if split_idx < 1 or split_idx >= len(X):
        raise ValueError(f"Invalid time-based split index {split_idx} for {len(X)} rows.")

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    split_timestamp = str(timestamps.iloc[split_idx])

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_tracking_uri = (
        tracking_uri or f"sqlite:///{(out_path.parent / 'mlflow.db').as_posix()}"
    )

    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_child_samples": 10,
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": -1,
    }

    X_train_arr = np.ascontiguousarray(X_train.to_numpy(dtype=np.float32))
    X_test_arr = np.ascontiguousarray(X_test.to_numpy(dtype=np.float32))
    y_train_arr = np.ascontiguousarray(y_train.to_numpy(dtype=np.int32))

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train_arr, y_train_arr)

    y_pred = model.predict(X_test_arr)
    y_prob = (
        model.predict_proba(X_test_arr)[:, 1] if len(model.classes_) > 1 else y_pred.astype(float)
    )

    accuracy = round(float(accuracy_score(y_test, y_pred)), 4)
    f1 = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
    precision = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
    recall = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
    roc_auc: float | None = None
    pr_auc: float | None = None
    if y_test.nunique() > 1:
        roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
        pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)

    fault_rate = round(float(y.mean()), 4)

    model_file = out_path / "model.joblib"
    joblib.dump(model, model_file)

    feature_importance = {
        col: int(imp) for col, imp in zip(FEATURE_COLUMNS, model.feature_importances_, strict=True)
    }
    metadata = {
        "target": TARGET_COLUMN,
        "split_strategy": "time_based_chronological",
        "split_timestamp": split_timestamp,
        "feature_columns": FEATURE_COLUMNS,
        "feature_importance": feature_importance,
        "metrics": {
            "accuracy": accuracy,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "num_train_rows": len(X_train),
        "num_test_rows": len(X_test),
        "fault_rate": fault_rate,
    }
    metadata_file = out_path / "metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Import MLflow after LightGBM training to avoid Windows native library conflicts
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.lightgbm

    mlflow.set_tracking_uri(resolved_tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="lightgbm-fault-classifier") as run:
        mlflow.log_params(params)
        mlflow.log_param("target", TARGET_COLUMN)
        mlflow.log_param("split_strategy", "time_based_chronological")
        mlflow.log_param("split_timestamp", split_timestamp)
        mlflow.log_param("num_train_rows", len(X_train))
        mlflow.log_param("num_test_rows", len(X_test))
        mlflow.log_param("features", ",".join(FEATURE_COLUMNS))

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("fault_rate", fault_rate)
        if roc_auc is not None:
            mlflow.log_metric("roc_auc", roc_auc)
        if pr_auc is not None:
            mlflow.log_metric("pr_auc", pr_auc)

        mlflow.log_artifact(str(metadata_file))
        mlflow.lightgbm.log_model(
            model,
            artifact_path="model",
            registered_model_name=registered_model_name,
        )
        run_id = run.info.run_id

    return TrainResult(
        run_id=run_id,
        model_path=str(model_file),
        tracking_uri=resolved_tracking_uri,
        num_train_rows=len(X_train),
        num_test_rows=len(X_test),
        fault_rate=fault_rate,
        accuracy=accuracy,
        f1=f1,
        precision=precision,
        recall=recall,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PulseLake LightGBM fault-risk model")
    parser.add_argument("--silver-dir", default="data/lakehouse/silver", help="Silver Parquet path")
    parser.add_argument("--output-dir", default="data/mlops/model", help="Local model artifact dir")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI")
    parser.add_argument("--n-estimators", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    result = train_fault_model(
        silver_dir=args.silver_dir,
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        seed=args.seed,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
