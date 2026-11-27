"""Data quality contracts (Pandera) and Spark quarantine routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

if TYPE_CHECKING:
    pass

VALID_STATUSES: tuple[str, ...] = ("CHARGING", "IDLE", "FAULT")

SILVER_PANDERA_SCHEMA = pa.DataFrameSchema(
    columns={
        "event_id": pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False),
        "station_id": pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False),
        "connector_id": pa.Column(int, checks=pa.Check.in_range(1, 16), nullable=False),
        "event_timestamp": pa.Column(pa.DateTime, nullable=False, coerce=True),
        "power_kw": pa.Column(float, checks=pa.Check.in_range(0.0, 500.0), nullable=False),
        "voltage_v": pa.Column(float, checks=pa.Check.in_range(100.0, 900.0), nullable=False),
        "temperature_c": pa.Column(float, checks=pa.Check.in_range(-40.0, 110.0), nullable=False),
        "soc_percent": pa.Column(float, checks=pa.Check.in_range(0.0, 100.0), nullable=False),
        "connector_status": pa.Column(
            str, checks=pa.Check.isin(list(VALID_STATUSES)), nullable=False
        ),
    },
    strict=False,
    coerce=True,
)


def validate_pandas_with_pandera(pdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate a Pandas DataFrame against ``SILVER_PANDERA_SCHEMA``.

    Returns ``(valid_df, invalid_df)`` where ``invalid_df`` contains failing rows.
    """
    if pdf.empty:
        return pdf.copy(), pdf.iloc[0:0].copy()

    try:
        validated = SILVER_PANDERA_SCHEMA.validate(pdf, lazy=True)
        return validated, pdf.iloc[0:0].copy()
    except SchemaErrors as exc:
        bad_indices = sorted(
            {idx for idx in exc.failure_cases["index"].dropna().tolist() if idx in pdf.index}
        )
        invalid_df = pdf.loc[bad_indices].copy()
        valid_df = pdf.drop(index=bad_indices).copy()
        return valid_df, invalid_df


def split_valid_and_quarantine(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Route Spark rows failing quality rules to a quarantine DataFrame.

    Rules mirror ``SILVER_PANDERA_SCHEMA`` so Spark-scale datasets are validated
    without driver collection, and every rejected row receives ``quarantine_reason``.
    """
    checks = [
        (
            F.col("event_id").isNull() | (F.length(F.trim(F.col("event_id"))) == 0),
            "null_or_empty_event_id",
        ),
        (
            F.col("station_id").isNull() | (F.length(F.trim(F.col("station_id"))) == 0),
            "null_or_empty_station_id",
        ),
        (
            F.col("connector_id").isNull() | ~F.col("connector_id").between(1, 16),
            "invalid_connector_id",
        ),
        (F.col("event_timestamp").isNull(), "null_event_timestamp"),
        (
            F.col("power_kw").isNull() | ~F.col("power_kw").between(0.0, 500.0),
            "invalid_power_kw",
        ),
        (
            F.col("voltage_v").isNull() | ~F.col("voltage_v").between(100.0, 900.0),
            "invalid_voltage_v",
        ),
        (
            F.col("temperature_c").isNull() | ~F.col("temperature_c").between(-40.0, 110.0),
            "invalid_temperature_c",
        ),
        (
            F.col("soc_percent").isNull() | ~F.col("soc_percent").between(0.0, 100.0),
            "invalid_soc_percent",
        ),
        (
            F.col("connector_status").isNull()
            | ~F.col("connector_status").isin(list(VALID_STATUSES)),
            "invalid_connector_status",
        ),
    ]

    reason_expr = F.concat_ws(
        ";",
        *[F.when(cond, F.lit(label)) for cond, label in checks],
    )

    annotated = df.withColumn(
        "quarantine_reason",
        F.when(F.length(reason_expr) > 0, reason_expr).otherwise(F.lit(None).cast("string")),
    )

    valid_df = annotated.filter(F.col("quarantine_reason").isNull()).drop("quarantine_reason")
    quarantine_df = annotated.filter(F.col("quarantine_reason").isNotNull())
    return valid_df, quarantine_df
