"""PySpark Medallion pipeline: Bronze -> Silver (+ Pandera Quarantine) -> Gold."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from spark.quality import split_valid_and_quarantine

RAW_TELEMETRY_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), True),
        StructField("station_id", StringType(), True),
        StructField("connector_id", IntegerType(), True),
        StructField("event_timestamp", StringType(), True),
        StructField("power_kw", DoubleType(), True),
        StructField("voltage_v", DoubleType(), True),
        StructField("temperature_c", DoubleType(), True),
        StructField("soc_percent", DoubleType(), True),
        StructField("connector_status", StringType(), True),
    ]
)


@dataclass(slots=True)
class MedallionMetrics:
    """Execution metrics for a Medallion pipeline run."""

    bronze_count: int
    duplicates_dropped: int
    silver_count: int
    quarantine_count: int
    quarantine_rate: float
    gold_kpi_count: int
    duration_sec: float


def create_spark_session(
    app_name: str = "PulseLake-Medallion",
    enable_kafka: bool = False,
    minio_endpoint: str | None = None,
    master: str = "local[2]",
) -> SparkSession:
    """Build a configured SparkSession for local or MinIO S3A execution."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
    )

    if enable_kafka:
        builder = builder.config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3",
        )

    endpoint = minio_endpoint or os.getenv("MINIO_ENDPOINT")
    if endpoint and minio_endpoint is not None:
        builder = (
            builder.config("spark.hadoop.fs.s3a.endpoint", endpoint)
            .config(
                "spark.hadoop.fs.s3a.access.key",
                os.getenv("MINIO_ROOT_USER", "minioadmin"),
            )
            .config(
                "spark.hadoop.fs.s3a.secret.key",
                os.getenv("MINIO_ROOT_PASSWORD", "minioadmin"),
            )
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_bronze_from_file(spark: SparkSession, input_path: str) -> DataFrame:
    """Read raw JSONL telemetry events into a Bronze DataFrame."""
    raw_df = spark.read.schema(RAW_TELEMETRY_SCHEMA).json(input_path)
    return raw_df.withColumn("_ingested_at", F.current_timestamp())


def read_bronze_from_kafka(
    spark: SparkSession,
    brokers: str,
    topic: str,
) -> DataFrame:
    """Read raw JSON telemetry events from Kafka/Redpanda in batch mode."""
    kafka_df = (
        spark.read.format("kafka")
        .option("kafka.bootstrap.servers", brokers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("endingOffsets", "latest")
        .load()
    )
    parsed = kafka_df.select(
        F.from_json(F.col("value").cast("string"), RAW_TELEMETRY_SCHEMA).alias("data"),
        F.col("timestamp").alias("_ingested_at"),
    ).select("data.*", "_ingested_at")
    return parsed


def transform_bronze_to_silver(bronze_df: DataFrame) -> tuple[DataFrame, DataFrame, int]:
    """Cast types, deduplicate on ``event_id``, and split valid vs quarantine rows.

    Returns ``(silver_df, quarantine_df, duplicates_dropped)``.
    """
    typed_df = bronze_df.withColumn(
        "event_timestamp", F.to_timestamp(F.col("event_timestamp"))
    ).withColumn("event_date", F.to_date(F.col("event_timestamp")))

    before_dedup = typed_df.count()
    # Keep rows with null event_id so quality checks route them to quarantine
    non_null_id = typed_df.filter(F.col("event_id").isNotNull())
    null_id = typed_df.filter(F.col("event_id").isNull())

    win = Window.partitionBy("event_id").orderBy(F.col("_ingested_at").asc_nulls_last())
    deduped_non_null = (
        non_null_id.withColumn("_rn", F.row_number().over(win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )
    deduped_df = deduped_non_null.unionByName(null_id)
    after_dedup = deduped_df.count()
    duplicates_dropped = before_dedup - after_dedup

    silver_df, quarantine_df = split_valid_and_quarantine(deduped_df)
    return silver_df, quarantine_df, duplicates_dropped


def build_gold_station_hourly_kpis(silver_df: DataFrame) -> DataFrame:
    """Aggregate Silver telemetry into hourly per-station KPIs (Gold layer)."""
    return (
        silver_df.withColumn("event_hour", F.date_trunc("hour", F.col("event_timestamp")))
        .groupBy("station_id", "event_hour")
        .agg(
            F.count("*").alias("event_count"),
            F.round(F.avg("power_kw"), 2).alias("avg_power_kw"),
            F.round(F.max("power_kw"), 2).alias("max_power_kw"),
            F.round(F.avg("voltage_v"), 2).alias("avg_voltage_v"),
            F.round(F.avg("temperature_c"), 2).alias("avg_temperature_c"),
            F.round(F.avg("soc_percent"), 2).alias("avg_soc_percent"),
            F.sum(F.when(F.col("connector_status") == "FAULT", 1).otherwise(0)).alias(
                "fault_count"
            ),
            F.sum(F.when(F.col("connector_status") == "CHARGING", 1).otherwise(0)).alias(
                "charging_count"
            ),
        )
        .withColumn("fault_rate", F.round(F.col("fault_count") / F.col("event_count"), 4))
        .withColumn("charging_ratio", F.round(F.col("charging_count") / F.col("event_count"), 4))
    )


def build_gold_ml_features(silver_df: DataFrame) -> DataFrame:
    """Create ML-ready feature dataset from Silver telemetry for fault prediction."""
    return silver_df.select(
        "event_id",
        "station_id",
        "connector_id",
        "event_timestamp",
        "event_date",
        F.hour("event_timestamp").alias("hour_of_day"),
        F.dayofweek("event_timestamp").alias("day_of_week"),
        "power_kw",
        "voltage_v",
        "temperature_c",
        "soc_percent",
        "connector_status",
        F.when(F.col("connector_status") == "FAULT", 1).otherwise(0).alias("is_fault"),
    )


def _write_parquet(
    df: DataFrame,
    output_path: str,
    partition_by: str | None = None,
) -> None:
    """Write a Spark DataFrame to Parquet, with PyArrow fallback on Windows without HADOOP_HOME."""
    use_spark_writer = (
        os.name != "nt" or bool(os.getenv("HADOOP_HOME")) or output_path.startswith("s3a://")
    )
    if use_spark_writer:
        writer = df.write.mode("overwrite")
        if partition_by:
            writer = writer.partitionBy(partition_by)
        writer.parquet(output_path)
        return

    target = Path(output_path)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    pdf = df.toPandas()
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    if partition_by:
        pq.write_to_dataset(table, root_path=str(target), partition_cols=[partition_by])
    else:
        pq.write_table(table, str(target / "part-00000.parquet"))


def run_medallion_pipeline(
    spark: SparkSession,
    source: str = "file",
    input_path: str = "data/bronze/ev_telemetry.jsonl",
    output_base: str = "data/lakehouse",
    brokers: str | None = None,
    topic: str | None = None,
) -> MedallionMetrics:
    """Execute the full Bronze -> Silver (+ Quarantine) -> Gold PySpark pipeline."""
    t0 = time.perf_counter()

    if source == "kafka":
        brokers = brokers or os.getenv("REDPANDA_BROKERS", "localhost:19092")
        topic = topic or os.getenv("KAFKA_TOPIC", "ev_telemetry")
        bronze_df = read_bronze_from_kafka(spark, brokers=brokers, topic=topic)
    elif source == "file":
        bronze_df = read_bronze_from_file(spark, input_path=input_path)
    else:
        raise ValueError(f"Unsupported source: {source!r}. Expected 'file' or 'kafka'.")

    bronze_df = bronze_df.cache()
    bronze_count = bronze_df.count()
    _write_parquet(bronze_df, f"{output_base}/bronze/ev_telemetry")

    silver_df, quarantine_df, duplicates_dropped = transform_bronze_to_silver(bronze_df)
    silver_df = silver_df.cache()
    quarantine_df = quarantine_df.cache()

    silver_count = silver_df.count()
    quarantine_count = quarantine_df.count()

    _write_parquet(
        silver_df,
        f"{output_base}/silver/ev_telemetry_events",
        partition_by="event_date",
    )
    _write_parquet(quarantine_df, f"{output_base}/quarantine/ev_telemetry")

    gold_kpis_df = build_gold_station_hourly_kpis(silver_df).cache()
    gold_kpi_count = gold_kpis_df.count()
    _write_parquet(gold_kpis_df, f"{output_base}/gold/station_hourly_kpis")

    gold_ml_df = build_gold_ml_features(silver_df)
    _write_parquet(gold_ml_df, f"{output_base}/gold/ml_features")

    duration = max(time.perf_counter() - t0, 1e-6)
    quarantine_rate = round(quarantine_count / bronze_count, 4) if bronze_count > 0 else 0.0

    bronze_df.unpersist()
    silver_df.unpersist()
    quarantine_df.unpersist()
    gold_kpis_df.unpersist()

    return MedallionMetrics(
        bronze_count=bronze_count,
        duplicates_dropped=duplicates_dropped,
        silver_count=silver_count,
        quarantine_count=quarantine_count,
        quarantine_rate=quarantine_rate,
        gold_kpi_count=gold_kpi_count,
        duration_sec=round(duration, 3),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PulseLake PySpark Medallion Job")
    parser.add_argument("--source", choices=["file", "kafka"], default="file")
    parser.add_argument("--input", default="data/bronze/ev_telemetry.jsonl")
    parser.add_argument("--output-base", default="data/lakehouse")
    parser.add_argument("--brokers", default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--minio-endpoint", default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    spark = create_spark_session(
        enable_kafka=(args.source == "kafka"),
        minio_endpoint=args.minio_endpoint,
    )
    try:
        metrics = run_medallion_pipeline(
            spark=spark,
            source=args.source,
            input_path=args.input,
            output_base=args.output_base,
            brokers=args.brokers,
            topic=args.topic,
        )
        print(
            f"[spark-medallion] bronze={metrics.bronze_count} "
            f"dups_dropped={metrics.duplicates_dropped} silver={metrics.silver_count} "
            f"quarantine={metrics.quarantine_count} ({metrics.quarantine_rate:.2%}) "
            f"gold_kpis={metrics.gold_kpi_count} duration={metrics.duration_sec}s"
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
