"""Suivi des erreurs dans l'API : /observations et /monitoring."""

import pytest

from tests.test_api import client_for, model_path  # noqa: F401  (fixture réutilisée)


def test_observation_updates_error_and_triggers_alert(model_path):  # noqa: F811
    with client_for("staging", model_path) as client:
        premier, second = client.post("/predict", json={"horizon_days": 2}).json()["forecast"]
        juste = client.post(
            "/observations", json={"date": premier["date"], "consumption_gwh": premier["consumption_gwh"]}
        ).json()
        assert juste["abs_pct_error"] == 0.0 and juste["alert"] is False
        # Valeur réelle deux fois plus basse que prévu : erreur de 100 %, au-dessus du seuil de 3,5 %.
        faux = client.post(
            "/observations", json={"date": second["date"], "consumption_gwh": second["consumption_gwh"] / 2}
        ).json()
        assert faux["abs_pct_error"] == pytest.approx(100.0, rel=1e-2)
        assert faux["alert"] is True
        etat = client.get("/monitoring").json()
    assert etat["observations"] == 2
    assert etat["rolling_mape_percent"] == pytest.approx(50.0, rel=1e-2)
    assert etat["alert_threshold_percent"] == 3.5


def test_observation_without_forecast_is_404(model_path):  # noqa: F811
    with client_for("dev", model_path) as client:
        reponse = client.post("/observations", json={"date": "1999-01-01", "consumption_gwh": 100})
    assert reponse.status_code == 404


@pytest.mark.parametrize("valeur", [0, -5])
def test_non_positive_observation_is_rejected(model_path, valeur):  # noqa: F811
    with client_for("dev", model_path) as client:
        reponse = client.post("/observations", json={"date": "2017-01-01", "consumption_gwh": valeur})
    assert reponse.status_code == 422


def test_alert_threshold_depends_on_environment(model_path):  # noqa: F811
    seuils = {}
    for environnement in ("dev", "staging", "prod"):
        with client_for(environnement, model_path) as client:
            seuils[environnement] = client.get("/monitoring").json()["alert_threshold_percent"]
    assert seuils == {"dev": 10.0, "staging": 3.5, "prod": 3.5}


def test_api_key_is_optional_then_enforced(model_path, monkeypatch):  # noqa: F811
    with client_for("dev", model_path) as client:  # sans API_KEY : API ouverte comme avant
        assert client.post("/predict", json={"horizon_days": 1}).status_code == 200
    monkeypatch.setenv("API_KEY", "cle-de-test")
    with client_for("dev", model_path) as client:
        assert client.post("/predict", json={"horizon_days": 1}).status_code == 401
        assert (
            client.post("/predict", json={"horizon_days": 1}, headers={"X-API-Key": "mauvaise"}).status_code
            == 401
        )
        assert (
            client.post(
                "/predict", json={"horizon_days": 1}, headers={"X-API-Key": "cle-de-test"}
            ).status_code
            == 200
        )
        # Les sondes et les métriques restent ouvertes (Docker et Prometheus).
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200


def test_error_state_is_persisted_across_app_restarts(model_path, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("ERROR_STATE_DIR", str(tmp_path))
    with client_for("staging", model_path) as client:
        premier = client.post("/predict", json={"horizon_days": 1}).json()["forecast"][0]
        client.post(
            "/observations",
            json={"date": premier["date"], "consumption_gwh": premier["consumption_gwh"] * 1.1},
        )
    with client_for("staging", model_path) as client:  # « redémarrage » : nouvelle application
        assert client.get("/monitoring").json()["observations"] == 1
