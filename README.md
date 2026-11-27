# PulseLake MLOps

**End-to-end Data Engineering & MLOps platform (0 € budget)** for EV charging station telemetry: streaming ingestion (**Redpanda / Kafka**), distributed Medallion processing & data quality (**PySpark + Pandera**), analytics warehouse (**dbt Core** on **DuckDB** / **GCP BigQuery Sandbox**), fault-risk ML (**LightGBM + MLflow**), real-time scoring (**FastAPI + Prometheus**), automated drift detection (**Evidently AI**), and cloud-native packaging (**Terraform + Kubernetes + GitHub Actions**).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        P[Python Producer<br/>100k+ EV events] -->|Kafka / JSONL| R[Redpanda / Bronze]
    end

    subgraph Lakehouse["PySpark Medallion + Quality"]
        R --> B[(Bronze Parquet)]
        B -->|Deduplicate + Pandera| S[(Silver Parquet)]
        B -->|Invalid / Anomalies| Q[(Quarantine Parquet)]
        S --> G[(Gold Parquet)]
    end

    subgraph Warehouse["dbt Core"]
        S --> DBT[stg_ev_telemetry<br/>dim_stations<br/>fct_station_hourly_kpis<br/>fct_station_daily_sla]
        DBT -->|Local CI| DUCK[(DuckDB)]
        DBT -->|Cloud 0€| BQ[(GCP BigQuery Sandbox)]
    end

    subgraph MLOps["MLOps & Monitoring"]
        S -->|Train| LGBM[LightGBM + MLflow<br/>Model Registry]
        LGBM --> API[FastAPI /predict<br/>+ /metrics]
        API --> PROM[Prometheus]
        S -->|Reference| EV[Evidently AI<br/>Drift CronJob]
        R -->|Current Batch| EV
    end
```

---

## Measured End-to-End Benchmark (100,000 Events)

All metrics below were measured locally (`seed=42` for Bronze anomaly batch, `seed=99` for 5,000-event drift batch):

| Stage | Command / Module | Measured Result |
| :--- | :--- | :--- |
| **1. Streaming Ingestion** | `python -m ingestion.producer --num-events 100000 --mode anomaly` | **5.92 s** (~**16,892 events/s**) |
| **2. PySpark Medallion** | `python -m spark.medallion_job` | **54.47 s** — Bronze: `100,000` → Silver: `92,993` · Quarantine: `4,952` (`4.95%` rejected) |
| **3. dbt Analytics (DuckDB)** | `dbt build --project-dir dbt --profiles-dir dbt` | **6.35 s** — 4 models built (`dim_stations`: 20, `fct_station_daily_sla`: 20, `fct_station_hourly_kpis`: 60, `stg_ev_telemetry`: 92,993) |
| **4. LightGBM + MLflow** | `python -m mlops.train` | **40.92 s** — Train: `74,394` / Test: `18,599` (fault rate `4.92%`) · Accuracy `0.9999` · F1 `0.9995` · ROC-AUC `1.0` |
| **5. Evidently Drift Check** | `python -m mlops.drift` (92,993 ref vs 5,000 drift) | **14.51 s** — `dataset_drift: true` · `drift_share: 0.8` (4/5 columns drifted: `connector_status`, `power_kw`, `temperature_c`, `voltage_v`) |
| **6. FastAPI `/predict`** | `mlops.api` (100 requests) | **p50: 6.10 ms** · **p95: 7.14 ms** (Prometheus `/metrics` enabled) |

---

## Quickstart

### Prerequisites
- Python 3.10+, Java 17 (for PySpark)
- Docker & Docker Compose (for local Redpanda, MinIO, MLflow, Prometheus)
- Optional: `terraform`, `kubeconform`

### Run Local Stack & Full Pipeline
```bash
# 1. Start Redpanda, MinIO, MLflow, Prometheus
make up

# 2. Run full local pipeline (100k events -> PySpark -> dbt -> LightGBM -> Evidently)
make demo

# 3. Start FastAPI scoring service (http://localhost:8000/docs & /metrics)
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
├── ingestion/                 # EV telemetry schema & Redpanda/JSONL producer (normal, anomaly, drift modes)
├── spark/                     # PySpark Medallion job (Bronze -> Silver + Quarantine -> Gold) + Pandera rules
├── dbt/                       # dbt Core models (staging + marts) & tests (DuckDB local + BigQuery Sandbox target)
├── mlops/                     # LightGBM + MLflow training, FastAPI + Prometheus API, Evidently drift job, Dockerfile
├── infra/
│   ├── terraform/             # Declarative GCP BigQuery datasets/tables (partitioned & clustered)
│   ├── k8s/                   # Kubernetes Namespace, Deployment, Service, and Drift CronJob manifests
│   └── prometheus/            # Prometheus scrape config for FastAPI /metrics
├── tests/                     # Unit & integration tests (ingestion, PySpark Medallion, MLOps API/train/drift)
├── docker-compose.yml         # Local 0€ stack (Redpanda, Redpanda Console, MinIO, MLflow, Prometheus)
└── Makefile                   # Unified developer & CI entrypoint
```
