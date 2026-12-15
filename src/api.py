"""API de prévision de la consommation électrique journalière (GWh).

Le même code sert les trois environnements ; seul APP_ENV change, ce qui charge
configs/<env>.yaml (horizon par défaut et maximal, niveau de journalisation).

Routes :
- GET  /health   sonde de vie (le processus répond) ;
- GET  /ready    sonde de disponibilité (le modèle est chargé) ;
- GET  /model    modèles servis, performances de backtest et traçabilité ;
- POST /predict  prévision court terme (≤ seuil) ou long terme ;
- POST /observations  valeur réelle observée : erreur de prévision et MAPE glissant ;
- GET  /monitoring    état du suivi des erreurs (MAPE glissant, seuil, alerte) ;
- GET  /metrics       métriques Prometheus (trafic, latence, modèle, erreurs de prévision).

Variables facultatives :
- API_KEY : si elle est définie, POST /predict et POST /observations exigent l'en-tête
  X-API-Key (les sondes, /model et /metrics restent ouverts pour Docker et Prometheus) ;
- ERROR_STATE_DIR : dossier où le suivi des erreurs est enregistré (sinon, en mémoire seulement).
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date as Date
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import yaml
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from src.common import ROOT
from src.error_tracking import ErrorTracker
from src.monitoring import CONTENT_TYPE, Monitoring

ENVIRONNEMENTS = {"dev", "staging", "prod"}
logger = logging.getLogger("api")


# --------------------------------------------------------------------------- configuration


class EnvironmentConfig(BaseModel):
    environment: str
    forecast_horizon_default: int = Field(ge=1)
    forecast_horizon_max: int = Field(ge=1)
    log_level: str = "info"
    # MAPE glissant (%) au-delà duquel la dégradation du modèle est signalée.
    alert_mape_percent: float = Field(default=5.0, gt=0)


def load_environment_config(environment: str | None = None) -> EnvironmentConfig:
    nom = (environment or os.getenv("APP_ENV", "dev")).lower()
    if nom not in ENVIRONNEMENTS:
        raise RuntimeError(f"APP_ENV doit valoir dev, staging ou prod (reçu : {nom}).")
    with (ROOT / "configs" / f"{nom}.yaml").open(encoding="utf-8") as flux:
        config = EnvironmentConfig(**yaml.safe_load(flux))
    if config.forecast_horizon_default > config.forecast_horizon_max:
        raise RuntimeError("L'horizon par défaut dépasse l'horizon maximal.")
    return config


# --------------------------------------------------------------------------- schémas


class PredictionRequest(BaseModel):
    horizon_days: int | None = Field(
        default=None, ge=1, description="Nombre de jours à prévoir ; défaut selon l'environnement."
    )


class ObservationRequest(BaseModel):
    date: Date
    consumption_gwh: float = Field(gt=0, description="Consommation réellement observée (GWh).")


class ForecastPoint(BaseModel):
    date: Date
    consumption_gwh: float


class PredictionResponse(BaseModel):
    environment: str
    model_version: str
    horizon_type: str
    model: str
    unit: str
    forecast: list[ForecastPoint]


# --------------------------------------------------------------------------- service


class ForecastService:
    """Charge l'artefact du pipeline et calcule les prévisions."""

    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.history: pd.Series = bundle["history"]
        self.last_date = self.history.index[-1]
        self.short_max = int(bundle["short_term_max_days"])

    @classmethod
    def from_path(cls, path: Path) -> ForecastService:
        if not path.exists():
            raise FileNotFoundError(f"Modèle absent ({path}) : lancez `dvc repro`.")
        return cls(joblib.load(path))

    def term(self, horizon: int) -> str:
        return "short" if horizon <= self.short_max else "long"

    def model_name(self, horizon: int) -> str:
        return self.bundle[f"{self.term(horizon)}_term"]["name"]

    @lru_cache(maxsize=512)
    def forecast(self, horizon: int) -> tuple[float, ...]:
        modele = self.bundle[f"{self.term(horizon)}_term"]["forecaster"]
        return tuple(float(v) for v in modele.predict(self.history, horizon))

    def dates(self, horizon: int) -> pd.DatetimeIndex:
        return pd.date_range(self.last_date + pd.Timedelta(days=1), periods=horizon, freq="D")


def create_app(config: EnvironmentConfig | None = None, model_path: Path | str | None = None) -> FastAPI:
    """Fabrique de l'application : facilite les tests de chaque environnement."""
    config = config or load_environment_config()
    chemin = Path(model_path or os.getenv("MODEL_PATH", ROOT / "models" / "forecaster.joblib"))
    logging.basicConfig(level=config.log_level.upper())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Chargement au démarrage ; si le modèle manque, l'API démarre quand même
        # (/health répond) et /ready signale l'indisponibilité.
        charger_modele()
        yield

    app = FastAPI(
        title="Prévision de consommation électrique",
        version="1.0.0",
        description=f"Environnement **{config.environment}** — prévisions journalières en GWh.",
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.service = None
    dossier_etat = os.getenv("ERROR_STATE_DIR")
    suivi = ErrorTracker(
        config.alert_mape_percent,
        state_path=Path(dossier_etat) / f"error_tracker_{config.environment}.json" if dossier_etat else None,
    )
    app.state.error_tracker = suivi
    monitoring = Monitoring(config.environment)
    app.state.monitoring = monitoring

    @app.middleware("http")
    async def mesurer(request, call_next):
        debut = time.perf_counter()
        reponse = await call_next(request)
        route = request.scope.get("route")
        # Gabarit de la route (et non l'URL) : peu de séries différentes dans Prometheus.
        monitoring.record_request(
            route.path if route else "inconnu", reponse.status_code, time.perf_counter() - debut
        )
        return reponse

    def charger_modele() -> ForecastService | None:
        if app.state.service is None:
            try:
                app.state.service = ForecastService.from_path(chemin)
            except FileNotFoundError as erreur:
                logger.warning(str(erreur))
                return None
            logger.info("Modèle %s chargé depuis %s", app.state.service.bundle["model_version"], chemin)
            monitoring.set_model(app.state.service.bundle["model_version"])
        return app.state.service

    cle_attendue = os.getenv("API_KEY") or None

    def verifier_cle(x_api_key: str | None = Header(default=None)) -> None:
        """Contrôle la clé d'API sur les routes qui écrivent ou consomment du calcul."""
        if cle_attendue is None:
            return
        if x_api_key is None or not secrets.compare_digest(x_api_key, cle_attendue):
            raise HTTPException(status_code=401, detail="Clé d'API absente ou invalide (en-tête X-API-Key).")

    def service_requis() -> ForecastService:
        service = charger_modele()
        if service is None:
            raise HTTPException(status_code=503, detail="Modèle indisponible : lancez `dvc repro`.")
        return service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "environment": config.environment}

    @app.get("/ready")
    def ready() -> dict:
        service = service_requis()
        return {
            "status": "ready",
            "environment": config.environment,
            "model_version": service.bundle["model_version"],
        }

    @app.get("/model")
    def model() -> dict:
        service = service_requis()
        bundle = service.bundle
        return {
            "environment": config.environment,
            "model_version": bundle["model_version"],
            "created_at": bundle["created_at"],
            "data_until": service.last_date.date().isoformat(),
            "short_term": {
                "model": bundle["short_term"]["name"],
                "max_horizon_days": service.short_max,
                "backtest": bundle["backtest"]["short"],
            },
            "long_term": {
                "model": bundle["long_term"]["name"],
                "max_horizon_days": config.forecast_horizon_max,
                "backtest": bundle["backtest"]["long"],
            },
            "trace": bundle["trace"],
        }

    @app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verifier_cle)])
    def predict(requete: PredictionRequest | None = None) -> dict:
        horizon = (requete.horizon_days if requete else None) or config.forecast_horizon_default
        if horizon > config.forecast_horizon_max:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Horizon maximal en {config.environment} : "
                    f"{config.forecast_horizon_max} jours (demandé : {horizon})."
                ),
            )
        service = service_requis()
        valeurs = service.forecast(horizon)
        jours = service.dates(horizon)
        suivi.remember(jours, valeurs)
        monitoring.record_prediction(service.term(horizon), service.model_name(horizon))
        return {
            "environment": config.environment,
            "model_version": service.bundle["model_version"],
            "horizon_type": service.term(horizon),
            "model": service.model_name(horizon),
            "unit": "GWh",
            "forecast": [
                {"date": jour.date(), "consumption_gwh": round(valeur, 3)}
                for jour, valeur in zip(jours, valeurs, strict=False)
            ],
        }

    @app.post("/observations", dependencies=[Depends(verifier_cle)])
    def observations(observation: ObservationRequest) -> dict:
        """Compare une valeur réelle à la prévision mémorisée pour cette date."""
        erreur = suivi.observe(observation.date, observation.consumption_gwh)
        if erreur is None:
            raise HTTPException(status_code=404, detail="Aucune prévision mémorisée pour cette date.")
        return {"date": observation.date, "abs_pct_error": round(erreur, 3), **suivi.summary()}

    @app.get("/monitoring")
    def monitoring_state() -> dict:
        return {"environment": config.environment, **suivi.summary()}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        monitoring.update_errors(suivi.summary())
        return Response(content=monitoring.render(), media_type=CONTENT_TYPE)

    return app


app = create_app()
