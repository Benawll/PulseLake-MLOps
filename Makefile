.PHONY: help up down logs ps lint test tf-check k8s-check dbt-build dbt-test ml-train ml-serve drift-check ci ingest-local spark-local demo

SHELL := /bin/bash
PYTHON ?= python
RUFF ?= ruff
PYTEST ?= pytest
TERRAFORM ?= terraform
DBT ?= dbt
KUBECONFORM ?= kubeconform

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

up: ## Start local stack (Redpanda, MinIO, MLflow, Prometheus)
	docker compose up -d

down: ## Stop local stack and remove containers
	docker compose down

logs: ## Tail docker compose logs
	docker compose logs -f

ps: ## List running containers
	docker compose ps

lint: ## Run ruff linter and formatter check
	$(RUFF) check .
	$(RUFF) format --check .

test: ## Run pytest suite
	$(PYTEST)

tf-check: ## Format check and validate Terraform configuration
	$(TERRAFORM) -chdir=infra/terraform fmt -check -recursive
	$(TERRAFORM) -chdir=infra/terraform init -backend=false -input=false
	$(TERRAFORM) -chdir=infra/terraform validate

k8s-check: ## Validate Kubernetes manifests with kubeconform
	$(KUBECONFORM) -strict -summary infra/k8s/

dbt-build: ## Run dbt models and tests against local DuckDB Silver Parquet
	$(DBT) build --project-dir dbt --profiles-dir dbt

dbt-test: ## Run dbt tests against local DuckDB
	$(DBT) test --project-dir dbt --profiles-dir dbt

ci: lint test tf-check ## Run all local CI checks

ingest-local: ## Generate 100k EV telemetry events (anomaly mode) to local JSONL
	$(PYTHON) -m ingestion.producer --num-events 100000 --mode anomaly --sink jsonl --output data/bronze/ev_telemetry.jsonl

spark-local: ## Run PySpark Medallion job (Bronze -> Silver + Quarantine -> Gold) on local JSONL
	$(PYTHON) -m spark.medallion_job --source file --input data/bronze/ev_telemetry.jsonl --output-base data/lakehouse

ml-train: ## Train LightGBM fault-risk model and log to MLflow
	$(PYTHON) -m mlops.train --silver-dir data/lakehouse/silver --output-dir data/mlops/model

ml-serve: ## Start FastAPI scoring service with Prometheus /metrics
	uvicorn mlops.api:app --host 0.0.0.0 --port 8000

drift-check: ## Generate drifted telemetry batch and run Evidently AI drift report
	$(PYTHON) -m ingestion.producer --num-events 5000 --mode drift --sink jsonl --output data/bronze/ev_telemetry_drift.jsonl --seed 99
	$(PYTHON) -m mlops.drift --reference data/lakehouse/silver --current data/bronze/ev_telemetry_drift.jsonl --output-dir data/mlops/reports

demo: ingest-local spark-local dbt-build ml-train drift-check ## Run full local pipeline (ingest + spark + dbt + ml + drift)
