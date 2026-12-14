"""Configuration Prometheus : trois cibles, et règles d'alerte qui n'utilisent que des métriques exposées."""

import re

import yaml

from src.common import ROOT
from tests.test_api import client_for, model_path  # noqa: F401  (fixture réutilisée)

MONITORING = ROOT / "monitoring"
ALERTES = [
    "ApiInjoignable",
    "ModeleNonCharge",
    "ErreursServeur",
    "LatenceElevee",
    "DegradationDuModele",
]


def charger(nom: str) -> dict:
    return yaml.safe_load((MONITORING / nom).read_text(encoding="utf-8"))


def test_prometheus_scrapes_the_three_environments():
    cibles = charger("prometheus.yml")["scrape_configs"][0]["static_configs"]
    environnements = {c["labels"]["environment"]: c["targets"] for c in cibles}
    assert environnements == {
        "dev": ["api-dev:8000"],
        "staging": ["api-staging:8000"],
        "prod": ["api-prod:8000"],
    }


def test_every_alert_has_a_condition_duration_and_summary():
    regles = charger("alerts.yml")["groups"][0]["rules"]
    assert [r["alert"] for r in regles] == ALERTES
    for regle in regles:
        assert regle["expr"] and regle["for"] and regle["annotations"]["summary"]


def test_alert_rules_only_use_metrics_exposed_by_the_api(model_path):  # noqa: F811
    with client_for("dev", model_path) as client:
        client.post("/predict", json={"horizon_days": 3})
        exposees = client.get("/metrics").text
    utilisees = set()
    for regle in charger("alerts.yml")["groups"][0]["rules"]:
        utilisees |= set(re.findall(r"\bforecast_[a-z_]+\b", regle["expr"]))
    assert utilisees, "aucune métrique forecast_* dans les règles"
    for nom in utilisees:
        assert re.search(rf"^{nom}[ {{]", exposees, re.MULTILINE), f"métrique absente de /metrics : {nom}"
