"""Smoke tests for PulseLake MLOps Step 1 repository setup."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_required_directories_exist() -> None:
    expected = [
        "ingestion",
        "spark",
        "dbt",
        "mlops",
        "infra/terraform",
        "infra/k8s",
        "scripts",
    ]
    for rel in expected:
        assert (ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_docker_compose_valid_yaml_and_services() -> None:
    compose_path = ROOT / "docker-compose.yml"
    assert compose_path.is_file()
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = data.get("services", {})
    for required in ("redpanda", "minio", "mlflow", "prometheus"):
        assert required in services, f"Missing service in docker-compose.yml: {required}"
