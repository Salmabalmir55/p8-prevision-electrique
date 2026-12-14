"""Métriques Prometheus du service de prévision.

Un objet `Monitoring` par application : chaque environnement (et chaque test) a son propre
registre, donc ses propres compteurs. Les métriques sont exposées par la route /metrics.
Le suivi des erreurs de prévision (src/error_tracking.py) y est publié sous forme de jauges.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

CONTENT_TYPE = CONTENT_TYPE_LATEST


class Monitoring:
    def __init__(self, environment: str):
        self.environment = environment
        self.registry = CollectorRegistry()
        reg = self.registry
        self.requests = Counter(
            "forecast_http_requests_total", "Requêtes HTTP", ["endpoint", "status"], registry=reg
        )
        self.latency = Histogram(
            "forecast_http_request_seconds", "Latence des requêtes", ["endpoint"], registry=reg
        )
        self.predictions = Counter(
            "forecast_predictions_total", "Prévisions servies", ["horizon_type", "model"], registry=reg
        )
        self.model_loaded = Gauge("forecast_model_loaded", "1 si le modèle est chargé", registry=reg)
        self.model_info = Gauge(
            "forecast_model_info", "Version du modèle servi (valeur 1)", ["model_version"], registry=reg
        )
        # Suivi des erreurs de prévision (alimenté depuis ErrorTracker.summary()).
        self.rolling_mape = Gauge(
            "forecast_rolling_mape_percent", "MAPE glissant des dernières observations (%)", registry=reg
        )
        self.mape_threshold = Gauge(
            "forecast_mape_threshold_percent", "Seuil d'alerte du MAPE glissant (%)", registry=reg
        )
        self.observations = Gauge(
            "forecast_observations_count", "Valeurs réelles reçues depuis le démarrage", registry=reg
        )
        self.model_loaded.set(0)

    def record_request(self, endpoint: str, status: int, seconds: float) -> None:
        self.requests.labels(endpoint=endpoint, status=str(status)).inc()
        self.latency.labels(endpoint=endpoint).observe(seconds)

    def record_prediction(self, horizon_type: str, model: str) -> None:
        self.predictions.labels(horizon_type=horizon_type, model=model).inc()

    def set_model(self, version: str) -> None:
        self.model_info.clear()
        self.model_info.labels(model_version=version).set(1)
        self.model_loaded.set(1)

    def update_errors(self, resume: dict) -> None:
        """Publie le résumé de ErrorTracker (MAPE glissant, seuil, nombre d'observations)."""
        self.rolling_mape.set(resume["rolling_mape_percent"])
        self.mape_threshold.set(resume["alert_threshold_percent"])
        self.observations.set(resume["observations"])

    def render(self) -> bytes:
        return generate_latest(self.registry)
