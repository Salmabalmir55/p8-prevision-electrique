"""Métriques Prometheus : module, route /metrics et trafic mesuré."""

from src.monitoring import Monitoring


def test_new_monitoring_reports_no_model():
    assert "forecast_model_loaded 0.0" in Monitoring("dev").render().decode()


def test_requests_predictions_and_model_are_exposed():
    suivi = Monitoring("dev")
    suivi.set_model("v1")
    suivi.record_request("/health", 200, 0.01)
    suivi.record_prediction("short", "prophet")
    texte = suivi.render().decode()
    assert "forecast_model_loaded 1.0" in texte
    assert 'forecast_model_info{model_version="v1"} 1.0' in texte
    assert 'forecast_http_requests_total{endpoint="/health",status="200"} 1.0' in texte
    assert 'forecast_predictions_total{horizon_type="short",model="prophet"} 1.0' in texte


def test_set_model_replaces_the_previous_version():
    suivi = Monitoring("dev")
    suivi.set_model("v1")
    suivi.set_model("v2")
    texte = suivi.render().decode()
    assert 'model_version="v2"' in texte
    assert 'model_version="v1"' not in texte


def test_registries_are_isolated_between_environments():
    dev, prod = Monitoring("dev"), Monitoring("prod")
    dev.record_request("/health", 200, 0.01)
    assert "forecast_http_requests_total{" not in prod.render().decode()


def test_error_tracking_summary_is_published_as_gauges():
    suivi = Monitoring("dev")
    suivi.update_errors({"rolling_mape_percent": 4.2, "alert_threshold_percent": 3.5, "observations": 6})
    texte = suivi.render().decode()
    assert "forecast_rolling_mape_percent 4.2" in texte
    assert "forecast_mape_threshold_percent 3.5" in texte
    assert "forecast_observations_count 6.0" in texte


# --------------------------------------------------------------------------- route /metrics
from tests.test_api import client_for, model_path  # noqa: E402, F401  (fixture réutilisée)


def test_metrics_route_exposes_traffic_and_model(model_path):  # noqa: F811
    with client_for("staging", model_path) as client:
        assert client.post("/predict", json={"horizon_days": 3}).status_code == 200
        assert client.post("/predict", json={"horizon_days": 999}).status_code == 422
        texte = client.get("/metrics").text
    assert "forecast_model_loaded 1.0" in texte
    assert 'forecast_model_info{model_version="test-1"} 1.0' in texte
    assert 'forecast_predictions_total{horizon_type="short",model="ridge"} 1.0' in texte
    assert 'forecast_http_requests_total{endpoint="/predict",status="200"} 1.0' in texte
    assert 'forecast_http_requests_total{endpoint="/predict",status="422"} 1.0' in texte


def test_metrics_without_model_report_not_loaded(tmp_path):
    with client_for("dev", tmp_path / "absent.joblib") as client:
        assert client.get("/health").status_code == 200
        texte = client.get("/metrics").text
    assert "forecast_model_loaded 0.0" in texte


def test_metrics_publish_the_forecast_error_tracking(model_path):  # noqa: F811
    with client_for("staging", model_path) as client:
        premier = client.post("/predict", json={"horizon_days": 1}).json()["forecast"][0]
        client.post(
            "/observations", json={"date": premier["date"], "consumption_gwh": premier["consumption_gwh"] / 2}
        )
        texte = client.get("/metrics").text
    assert "forecast_observations_count 1.0" in texte
    assert "forecast_mape_threshold_percent 3.5" in texte
    assert "forecast_rolling_mape_percent 100" in texte
