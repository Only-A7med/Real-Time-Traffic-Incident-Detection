"""The Docker Compose, Prometheus and Grafana files are consistent with each other and with
the metrics the service exports. Docker itself is not needed to run these checks."""

import json
import re
from pathlib import Path

import yaml
from prometheus_client import generate_latest

from incident_detection.monitoring.metrics import ServiceMetrics

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(relative: str) -> dict:
    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


def test_compose_services_and_mounted_files_exist():
    compose = load_yaml("docker-compose.yml")
    assert set(compose["services"]) == {"service", "prometheus", "grafana", "mlflow"}
    assert (ROOT / compose["services"]["service"]["build"]["dockerfile"]).is_file()
    for service in compose["services"].values():
        for volume in service.get("volumes", []):
            source = volume.split(":")[0]
            if source.startswith("./"):
                assert (ROOT / source).exists(), source


def test_prometheus_scrapes_the_service_port():
    config = load_yaml("docker/prometheus.yml")
    targets = [
        target
        for job in config["scrape_configs"]
        for group in job["static_configs"]
        for target in group["targets"]
    ]
    assert "service:8000" in targets


def test_grafana_queries_only_metrics_the_service_exports():
    exported = generate_latest(ServiceMetrics().registry).decode()
    families = set(re.findall(r"^# TYPE (\w+) ", exported, flags=re.MULTILINE))
    names = families | {f"{f}_{s}" for f in families for s in ("total", "sum", "count", "bucket")}
    dashboard = json.loads(
        (ROOT / "docker/grafana/dashboards/incident_detection.json").read_text(encoding="utf-8")
    )
    expressions = [t["expr"] for panel in dashboard["panels"] for t in panel.get("targets", [])]
    assert expressions
    for expr in expressions:
        for metric in re.findall(r"\btid_\w+", expr):
            assert metric in names, metric
