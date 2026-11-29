# PulseLake MLOps

**End-to-end Data Engineering & MLOps platform (0 € budget)** for EV charging station telemetry: streaming ingestion (**Redpanda / Kafka**), distributed Medallion processing & data quality (**PySpark + Pandera**), analytics warehouse (**dbt Core** on **DuckDB** / **GCP BigQuery Sandbox**), short-term fault-risk ML (**LightGBM + MLflow + MinIO**), real-time scoring (**FastAPI + Prometheus**), automated drift detection (**Evidently AI**), and cloud-native packaging (**Terraform + Kubernetes + GitHub Actions**).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        P[Python Producer<br/>100k synthetic EV events] -->|Kafka / JSONL| R[Redpanda / Bronze]
    end

    subgraph Lakehouse["PySpark Medallion + Quality"]
        R --> B[(Bronze Parquet)]
        B -->|Deduplicate + Native Spark Rules| S[(Silver Parquet)]
        B -->|Invalid / Anomalies| Q[(Quarantine Parquet)]
        S --> G[(Gold Parquet)]
    end

    subgraph Warehouse["dbt Core"]
        S --> DBT[stg_ev_telemetry<br/>dim_stations<br/>fct_station_hourly_kpis<br/>fct_station_daily_sla]
        DBT -->|Local / CI| DUCK[(DuckDB)]
        DBT -->|Cloud 0€ IaC| BQ[(GCP BigQuery Sandbox)]
    end

    subgraph MLOps["MLOps & Monitoring"]
        S -->|Time-based 80/20 Train| LGBM[LightGBM + MLflow<br/>Model Registry + MinIO]
        LGBM --> API[FastAPI /predict<br/>+ /metrics]
        API --> PROM[Prometheus]
        S -->|Reference| EV[Evidently AI<br/>Drift CronJob]
        R -->|Current Batch| EV
    end
```

---

## Measured End-to-End Benchmark (100,000 Synthetic Events)

All metrics below were measured locally against the live Docker Compose stack (`Redpanda v24.2.4`, `Redpanda Console v2.7.2`, `MinIO`, `MLflow v3.18.0`, `Prometheus v2.54.1`) with reproducible seeds (`seed=42` for the 100k anomaly batch, `seed=99` for the 5,000-event drift batch):

| Stage | Command / Mode | Measured Result |
| :--- | :--- | :--- |
| **1a. Streaming Ingestion (Redpanda)** | `python -m ingestion.producer --num-events 100000 --mode anomaly --sink kafka --seed 42` | **3.17 s** (~**31,504 events/s**) → `kafka://localhost:19092/ev_telemetry` (`9.28 MiB`, 100k messages verified in Redpanda Console) |
| **1b. Batch Ingestion (JSONL / CI)** | `python -m ingestion.producer --num-events 100000 --mode anomaly --sink jsonl --seed 42` | **3.12 s** (~**32,058 events/s**) → `data/bronze/ev_telemetry.jsonl` |
| **2. PySpark Medallion** | `python -m spark.medallion_job --source file` *(see Windows note below)* | **39.66 s** pipeline (`45.14 s` wall) — Bronze: `100,000` → Dedups dropped: `2,044` → Silver: `93,069` · Quarantine: `4,887` (`4.89%` rejected) · Gold KPIs: `60` |
| **3. dbt Analytics (DuckDB)** | `dbt build --project-dir dbt --profiles-dir dbt` | **5.49 s** wall (`1.60 s` dbt run) — **31/31 passed** (4 models + 27 data tests: `dim_stations`: 20, `fct_station_daily_sla`: 20, `fct_station_hourly_kpis`: 60, `stg_ev_telemetry`: 93,069) |
| **4. LightGBM + MLflow Docker** | `python -m mlops.train --tracking-uri http://localhost:5000` (MinIO `s3://mlflow/`) | **15.36 s** wall (`10.4 s` MLflow run) — Chronological 80/20 split on `next_event_fault` (`t+1`) · Train: `70,931` / Test: `17,733` (positive rate `4.31%`) · Accuracy `0.9759` · **Precision `0.7392`** · **Recall `0.7004`** · **F1 `0.7193`** · **ROC-AUC `0.8838`** · **PR-AUC `0.6124`** (`pulselake-ev-fault-risk v1` registered) |
| **5. Evidently Drift Check** | `python -m mlops.drift` (`93,069` ref vs `5,000` drift batch) | **4.13 s** — `dataset_drift: true` · `drift_share: 0.8` (4/5 columns drifted: `connector_status`, `power_kw`, `temperature_c`, `voltage_v`) |
| **6. FastAPI `/predict`** | `uvicorn mlops.api:app` (100 HTTP requests) | **p50: 5.99 ms** · **p95: 7.98 ms** (`/health` model loaded + Prometheus `/metrics` verified) |

---

## Methodological & Architectural Notes

- **Synthetic telemetry & controlled scenarios**: All telemetry data is generated synthetically in `ingestion/schema.py` using per-`(station_id, connector_id)` state transitions (`NORMAL → PRE_FAULT → FAULT`) with overlapping Gaussian thermal/voltage distributions, false alarms (self-recovery), and abrupt unannounced faults. Controlled anomalies (`~5%`), duplicate events (`~2%`), and distribution shifts (`4/5` columns in `drift` mode) are injected intentionally to validate quarantine routing and Evidently AI drift alerts end to end.
- **Short-term fault prediction (`t → t+1`) without temporal leakage**: Rather than classifying the instantaneous `connector_status == "FAULT"` on the same row, `mlops/features.py` builds a supervised dataset predicting whether an operational (`CHARGING`/`IDLE`) connector will fault on its next telemetry event (`next_event_fault`), evaluated via a strict **chronological 80/20 split** on `event_timestamp` with `PR-AUC` alongside `ROC-AUC`, `Precision`, `Recall`, and `F1`.
- **Spark quality rules mirroring Pandera**: `spark/quality.py` defines the authoritative `SILVER_PANDERA_SCHEMA` contract (validated in unit tests via Pandera) and executes an exact mirror of those rules as **native PySpark Column expressions** inside `split_valid_and_quarantine()`, avoiding Python UDF serialization overhead and driver collection at Spark scale.
- **Static IaC & Kubernetes validation (0 € budget)**: Terraform (`infra/terraform/`, GCP BigQuery partitioned & clustered tables) and Kubernetes manifests (`infra/k8s/`, including the `fetch-model` `initContainer` populating `/app/model` before `scoring-api` mounts it read-only) are validated statically in CI (`terraform fmt -check`, `terraform validate`, `kubeconform -strict`) without provisioning paid cloud infrastructure.

---

## Limites connues & pistes d'industrialisation

- **PySpark `--source kafka` sous Windows natif** : le chargement dynamique du package Maven `spark-sql-kafka-0-10` appelle `FileUtil.chmod` via Hadoop (`winutils.exe` / `HADOOP_HOME`), indisponible sans setup Hadoop natif sur Windows. Les 100 000 événements sont bien ingérés dans Redpanda (`--sink kafka`) et vérifiés dans Redpanda Console, tandis que le job PySpark est exécuté en mode `--source file` sur le poste Windows (le mode `--source kafka` fonctionne nativement sous Linux/conteneur).
- **Features temporelles stateless au serving** : l'API FastAPI `/predict` score chaque lecture individuellement (`power_kw`, `voltage_v`, `temperature_c`, `soc_percent`, `connector_id`, `hour_of_day`, `temp_voltage_ratio`). En production, un *Feature Store* en ligne (ex. Redis / Feast) permettrait d'exposer des agrégations glissantes par borne (`Δtemp_5m`, `min_voltage_10m`) en cohérence train/serving.
- **Stockage & orchestration** : le Lakehouse local écrit en Parquet (sans transactions ACID Delta/Iceberg), et l'orchestration est gérée par `Makefile` / `CronJob` Kubernetes plutôt que par un orchestrateur dédié (Airflow / Dagster) avec gestion de *backfills*, retries et alerting Slack/PagerDuty.
- **Sécurité & secrets** : les identifiants locaux MinIO (`minioadmin`) et les manifestes K8s (`optional: true` sur `secretKeyRef`) sont destinés au développement local ; une mise en production imposerait un gestionnaire de secrets (External Secrets / GCP Secret Manager), TLS sur Kafka/MLflow et une image `scoring-api` non-root durcie.

---

## Quickstart

### Prerequisites
- Python 3.10+, Java 17 (for PySpark)
- Docker & Docker Compose (for local Redpanda, Redpanda Console, MinIO, MLflow, Prometheus)
- Optional: `terraform`, `kubeconform`

### Run Local Stack & Full Pipeline
```bash
# 1. Start Redpanda, Redpanda Console, MinIO, MLflow, Prometheus
make up

# 2. Ingest 100k events into Redpanda (and JSONL for local Windows Spark)
python -m ingestion.producer --num-events 100000 --mode anomaly --sink kafka --seed 42
make ingest-local

# 3. Run Medallion -> dbt -> LightGBM (logged to MLflow Docker) -> Evidently
make spark-local
make dbt-build
MLFLOW_S3_ENDPOINT_URL=http://localhost:9000 AWS_ACCESS_KEY_ID=minioadmin AWS_SECRET_ACCESS_KEY=minioadmin \
  python -m mlops.train --silver-dir data/lakehouse/silver --output-dir data/mlops/model --tracking-uri http://localhost:5000
make drift-check

# 4. Start FastAPI scoring service (http://localhost:8000/docs & /metrics)
make ml-serve
```

### Run Quality Gates & CI Checks
```bash
make lint       # ruff check + ruff format --check
make test       # pytest suite
make tf-check   # terraform fmt -check + init -backend=false + validate
make k8s-check  # kubeconform -strict -summary infra/k8s/
make dbt-build  # dbt models + data tests on DuckDB
```

---

## Repository Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions: ruff, pytest, E2E pipeline, dbt, terraform, kubeconform, docker build
├── ingestion/                 # EV telemetry schema (stateful time series) & Redpanda/JSONL producer
├── spark/                     # PySpark Medallion job (Bronze -> Silver + Quarantine -> Gold) + Pandera contract
├── dbt/                       # dbt Core models (staging + marts) & 27 data tests (DuckDB local + BigQuery Sandbox)
├── mlops/                     # LightGBM + MLflow (t+1 chronological split), FastAPI + Prometheus API, Evidently drift
├── infra/
│   ├── terraform/             # Declarative GCP BigQuery datasets/tables (partitioned & clustered)
│   ├── k8s/                   # Kubernetes Namespace, Deployment (+ fetch-model initContainer), Service, Drift CronJob
│   └── prometheus/            # Prometheus scrape config for FastAPI /metrics
├── tests/                     # Unit & integration tests (ingestion, PySpark Medallion, MLOps API/train/drift)
├── docker-compose.yml         # Local 0€ stack (Redpanda, Redpanda Console, MinIO, MLflow v3.18, Prometheus)
└── Makefile                   # Unified developer & CI entrypoint
```
