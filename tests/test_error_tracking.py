"""Suivi des erreurs de prévision : erreur en %, MAPE glissant, seuil d'alerte."""

import pandas as pd
import pytest

from src.error_tracking import ErrorTracker


def jour(texte: str):
    return pd.Timestamp(texte).date()


def tracker_avec_previsions(**options) -> ErrorTracker:
    suivi = ErrorTracker(alert_mape=5.0, **options)
    suivi.remember(pd.date_range("2017-01-01", periods=3), [100.0, 200.0, 100.0])
    return suivi


def test_error_is_absolute_percentage_of_actual_value():
    suivi = tracker_avec_previsions()
    assert suivi.observe(jour("2017-01-01"), 110.0) == pytest.approx(9.0909, rel=1e-3)
    assert suivi.observe(jour("2017-01-02"), 200.0) == 0.0
    assert suivi.rolling_mape == pytest.approx(4.5454, rel=1e-3)


def test_unknown_date_returns_none_and_counts_nothing():
    suivi = tracker_avec_previsions()
    assert suivi.observe(jour("2020-01-01"), 100.0) is None
    assert suivi.observations == 0


def test_rolling_window_keeps_only_recent_errors():
    suivi = tracker_avec_previsions(window=2)
    for date_, reel in (("2017-01-01", 50.0), ("2017-01-02", 200.0), ("2017-01-03", 100.0)):
        suivi.observe(jour(date_), reel)
    assert suivi.rolling_mape == 0.0
    assert suivi.observations == 3


def test_alert_when_rolling_mape_exceeds_threshold():
    suivi = tracker_avec_previsions()
    assert suivi.alert is False
    suivi.observe(jour("2017-01-01"), 50.0)  # erreur de 100 %
    assert suivi.alert is True
    assert suivi.summary()["alert"] is True


def test_memory_is_bounded():
    suivi = ErrorTracker(alert_mape=5.0, memory=2)
    suivi.remember(pd.date_range("2017-01-01", periods=4), [1.0, 2.0, 3.0, 4.0])
    assert suivi.observe(jour("2017-01-01"), 1.0) is None
    assert suivi.observe(jour("2017-01-04"), 4.0) == 0.0


def test_replayed_observation_replaces_previous_one():
    suivi = tracker_avec_previsions()
    suivi.observe(jour("2017-01-01"), 110.0)  # erreur de 9,09 %
    suivi.observe(jour("2017-01-02"), 200.0)  # erreur de 0 %
    for _ in range(5):
        suivi.observe(jour("2017-01-01"), 110.0)  # même date rejouée
    assert suivi.observations == 2
    assert suivi.rolling_mape == pytest.approx(4.5454, rel=1e-3)


def test_corrected_observation_uses_latest_value():
    suivi = tracker_avec_previsions()
    suivi.observe(jour("2017-01-01"), 50.0)  # erreur de 100 %
    assert suivi.alert is True
    suivi.observe(jour("2017-01-01"), 100.0)  # valeur corrigée : erreur nulle
    assert suivi.rolling_mape == 0.0
    assert suivi.alert is False


def test_state_survives_a_restart(tmp_path):
    chemin = tmp_path / "etat" / "suivi.json"
    suivi = tracker_avec_previsions(state_path=chemin)
    suivi.observe(jour("2017-01-01"), 110.0)
    relance = ErrorTracker(alert_mape=5.0, state_path=chemin)
    assert relance.observations == 1
    assert relance.rolling_mape == pytest.approx(suivi.rolling_mape)
    # La prévision mémorisée est conservée : on peut encore observer une autre date.
    assert relance.observe(jour("2017-01-02"), 200.0) == 0.0


def test_corrupted_state_file_does_not_block_startup(tmp_path):
    chemin = tmp_path / "suivi.json"
    chemin.write_text("pas du json", encoding="utf-8")
    suivi = ErrorTracker(alert_mape=5.0, state_path=chemin)
    assert suivi.observations == 0 and suivi.rolling_mape == 0.0
