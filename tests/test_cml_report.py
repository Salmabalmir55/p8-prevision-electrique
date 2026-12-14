"""Rapport CML : contenu, échec du contrôle qualité, fichiers absents, dvc indisponible."""

import json

from scripts import cml_report

METRIQUES = {
    "status": "passed",
    "failures": [],
    "thresholds": {"max_mape_short": 3.5, "max_mape_long": 5.0},
    "selected": {
        "short": {"model": "prophet", "mae": 31.6, "rmse": 48.1, "mape": 2.3, "n_origins": 52},
        "long": {"model": "prophet", "mae": 25.3, "rmse": 31.0, "mape": 1.89, "n_origins": 7},
    },
    "models": {
        "naive": {"short": {"mape": 4.04}, "long": {"mape": 9.04}},
        "prophet": {"short": {"mape": 2.3}, "long": {"mape": 1.89}},
    },
}


def test_report_lists_selected_models_and_all_candidates():
    texte = cml_report.construire_rapport(METRIQUES, {}, "diff", "origin/develop")
    assert "Contrôle qualité : validé" in texte
    assert "| Court terme | prophet | 31.60 |" in texte
    assert "| naive | 4.04 | 9.04 |" in texte
    assert "Comparaison avec `origin/develop`" in texte


def test_report_shows_quality_gate_failures():
    refuse = {**METRIQUES, "status": "failed", "failures": ["short : MAPE 4.10 % > seuil 3.50 % (ridge)"]}
    texte = cml_report.construire_rapport(refuse, {}, "diff", "origin/develop")
    assert "REFUSÉ" in texte
    assert "- short : MAPE 4.10 % > seuil 3.50 % (ridge)" in texte


def test_report_without_metrics_does_not_crash():
    texte = cml_report.construire_rapport({}, {}, "diff", "origin/develop")
    assert "Aucune métrique disponible" in texte


def test_main_writes_the_report_file(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "metrics.json").write_text(json.dumps(METRIQUES), encoding="utf-8")
    monkeypatch.setattr(cml_report, "diff_metriques", lambda reference, cwd: "tableau de diff")
    sortie = cml_report.main("origin/develop", tmp_path)
    assert sortie == tmp_path / "reports" / "cml_report.md"
    assert "tableau de diff" in sortie.read_text(encoding="utf-8")


def test_diff_falls_back_when_dvc_is_missing(monkeypatch, tmp_path):
    def absent(*args, **kwargs):
        raise FileNotFoundError("dvc")

    monkeypatch.setattr(cml_report.subprocess, "run", absent)
    assert cml_report.diff_metriques("origin/develop", tmp_path) == cml_report.AUCUNE_DIFFERENCE
