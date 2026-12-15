"""Suivi des erreurs de prévision en service.

L'API mémorise les prévisions servies ; quand la consommation réelle d'un jour est connue,
on la compare à la prévision mémorisée. Le MAPE glissant (moyenne des dernières erreurs
absolues en %) mesure la dégradation du modèle et déclenche une alerte au-dessus du seuil.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path


class ErrorTracker:
    def __init__(
        self, alert_mape: float, window: int = 30, memory: int = 400, state_path: Path | str | None = None
    ):
        self.alert_mape = alert_mape
        self.observations = 0  # nombre de dates distinctes observées depuis le démarrage
        self._window = window
        # Une erreur par date : rejouer une observation remplace l'ancienne au lieu de s'y ajouter.
        self._errors: dict[date, float] = {}
        self._seen: set[date] = set()
        self._forecasts: dict[date, float] = {}
        self._memory = memory
        # Sans state_path, tout reste en mémoire ; avec, l'état survit au redémarrage de l'API.
        self._path = Path(state_path) if state_path else None
        self._load()

    def remember(self, days, values) -> None:
        """Mémorise la prévision de chaque date (la plus récente remplace l'ancienne)."""
        for jour, valeur in zip(days, values, strict=False):
            self._forecasts[jour.date()] = float(valeur)
        trop = len(self._forecasts) - self._memory
        for ancien in sorted(self._forecasts)[: max(0, trop)]:
            del self._forecasts[ancien]
        self._save()

    def observe(self, day: date, actual: float) -> float | None:
        """Erreur absolue en % pour cette date, ou None si aucune prévision n'est mémorisée."""
        prevu = self._forecasts.get(day)
        if prevu is None:
            return None
        erreur = abs(prevu - actual) / abs(actual) * 100
        self._errors.pop(day, None)  # la valeur la plus récente d'une date prime et redevient « récente »
        self._errors[day] = erreur
        while len(self._errors) > self._window:
            del self._errors[next(iter(self._errors))]
        self._seen.add(day)
        self.observations = len(self._seen)
        self._save()
        return erreur

    @property
    def rolling_mape(self) -> float:
        return sum(self._errors.values()) / len(self._errors) if self._errors else 0.0

    @property
    def alert(self) -> bool:
        return self.rolling_mape > self.alert_mape

    def summary(self) -> dict:
        return {
            "observations": self.observations,
            "window_size": len(self._errors),
            "rolling_mape_percent": round(self.rolling_mape, 3),
            "alert_threshold_percent": self.alert_mape,
            "alert": self.alert,
        }

    # ------------------------------------------------------------------ persistance

    def _save(self) -> None:
        if self._path is None:
            return
        etat = {
            "forecasts": {d.isoformat(): v for d, v in self._forecasts.items()},
            "errors": {d.isoformat(): v for d, v in self._errors.items()},
            "seen": sorted(d.isoformat() for d in self._seen),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporaire = self._path.with_suffix(".tmp")
        temporaire.write_text(json.dumps(etat), encoding="utf-8")
        os.replace(temporaire, self._path)  # remplacement atomique : jamais de fichier à moitié écrit

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            etat = json.loads(self._path.read_text(encoding="utf-8"))
            self._forecasts = {date.fromisoformat(d): float(v) for d, v in etat["forecasts"].items()}
            self._errors = {date.fromisoformat(d): float(v) for d, v in etat["errors"].items()}
            self._seen = {date.fromisoformat(d) for d in etat["seen"]}
        except (ValueError, KeyError, TypeError, OSError):
            # Fichier illisible : on repart d'un état vide plutôt que d'empêcher l'API de démarrer.
            self._forecasts, self._errors, self._seen = {}, {}, set()
        self.observations = len(self._seen)
