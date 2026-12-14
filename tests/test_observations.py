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
