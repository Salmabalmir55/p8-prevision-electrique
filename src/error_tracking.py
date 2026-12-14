"""Suivi des erreurs de prévision en service.

L'API mémorise les prévisions servies ; quand la consommation réelle d'un jour est connue,
on la compare à la prévision mémorisée. Le MAPE glissant (moyenne des dernières erreurs
absolues en %) mesure la dégradation du modèle et déclenche une alerte au-dessus du seuil.
"""

from __future__ import annotations

from datetime import date


class ErrorTracker:
    def __init__(self, alert_mape: float, window: int = 30, memory: int = 400):
        self.alert_mape = alert_mape
        self.observations = 0  # nombre de dates distinctes observées depuis le démarrage
        self._window = window
        # Une erreur par date : rejouer une observation remplace l'ancienne au lieu de s'y ajouter.
        self._errors: dict[date, float] = {}
        self._seen: set[date] = set()
        self._forecasts: dict[date, float] = {}
        self._memory = memory

    def remember(self, days, values) -> None:
        """Mémorise la prévision de chaque date (la plus récente remplace l'ancienne)."""
        for jour, valeur in zip(days, values, strict=False):
            self._forecasts[jour.date()] = float(valeur)
        trop = len(self._forecasts) - self._memory
        for ancien in sorted(self._forecasts)[: max(0, trop)]:
            del self._forecasts[ancien]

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
