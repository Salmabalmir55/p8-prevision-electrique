"""Configuration Grafana : tableau de bord cohérent avec /metrics, source de données et secrets."""

import json
import re

import yaml

from src.common import ROOT
from tests.test_api import client_for, model_path  # noqa: F401  (fixture réutilisée)

GRAFANA = ROOT / "monitoring" / "grafana"


def tableau() -> dict:
    return json.loads((GRAFANA / "dashboards" / "forecast.json").read_text(encoding="utf-8"))


def source() -> dict:
    texte = (GRAFANA / "provisioning" / "datasources" / "prometheus.yml").read_text(encoding="utf-8")
    return yaml.safe_load(texte)["datasources"][0]


def requetes() -> list[dict]:
    return [cible for panneau in tableau()["panels"] for cible in panneau["targets"]]


def test_dashboard_is_valid_and_has_panels():
    donnees = tableau()
    assert donnees["uid"] == "p8-forecast"
    ids = [p["id"] for p in donnees["panels"]]
    assert len(ids) >= 6 and len(ids) == len(set(ids))


def test_every_query_uses_the_provisioned_datasource():
    uid = source()["uid"]
    assert uid == "prometheus" and source()["url"] == "http://prometheus:9090"
    assert all(cible["datasource"]["uid"] == uid for cible in requetes())


def test_dashboard_only_queries_metrics_exposed_by_the_api(model_path):  # noqa: F811
    with client_for("dev", model_path) as client:
        client.post("/predict", json={"horizon_days": 3})
        exposees = client.get("/metrics").text
    utilisees = set()
    for cible in requetes():
        utilisees |= set(re.findall(r"\bforecast_[a-z_]+\b", cible["expr"]))
    assert utilisees, "aucune métrique forecast_* dans le tableau de bord"
    for nom in utilisees:
        # Les séries d'un histogramme sont exposées sous _bucket, _sum et _count.
        base = re.sub(r"_(bucket|sum|count)$", "", nom)
        assert re.search(rf"^{base}[ {{_]", exposees, re.MULTILINE), f"métrique absente de /metrics : {nom}"


def test_grafana_password_comes_from_env_not_from_the_repository():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    ligne = next(ligne for ligne in compose.splitlines() if "GF_SECURITY_ADMIN_PASSWORD" in ligne)
    assert "${GRAFANA_ADMIN_PASSWORD:?" in ligne
    exemple = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^GRAFANA_ADMIN_PASSWORD=$", exemple, re.MULTILINE), "le mot de passe doit rester vide"
