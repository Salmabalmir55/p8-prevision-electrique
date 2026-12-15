"""Promotion du meilleur modèle : premier déploiement, amélioration, régression, refus."""

import json

import pytest

from scripts import promote


def rapport(mape_court: float, mape_long: float, statut: str = "passed") -> dict:
    return {
        "status": statut,
        "selected": {
            "short": {"model": "prophet", "mae": 30.0, "mape": mape_court},
            "long": {"model": "prophet", "mae": 25.0, "mape": mape_long},
        },
    }


@pytest.fixture
def espace(tmp_path):
    """Fichiers d'une exécution du pipeline, dans un dossier temporaire."""
    (tmp_path / "forecaster.joblib").write_bytes(b"modele-courant")
    chemins = {
        "modele": tmp_path / "forecaster.joblib",
        "production": tmp_path / "production_model.joblib",
        "metriques": tmp_path / "metrics.json",
        "meilleur": tmp_path / "best_metrics.json",
    }

    def ecrire(contenu: dict) -> None:
        chemins["metriques"].write_text(json.dumps(contenu), encoding="utf-8")

    return chemins, ecrire


def test_score_is_sum_of_short_and_long_mape():
    assert promote.score(rapport(2.3, 1.9)) == pytest.approx(4.2)


def test_first_model_is_promoted(espace):
    chemins, ecrire = espace
    ecrire(rapport(2.3, 1.9))
    assert promote.promote(**chemins) is True
    assert chemins["production"].read_bytes() == b"modele-courant"
    assert json.loads(chemins["meilleur"].read_text())["best_score"] == pytest.approx(4.2)


def test_better_model_replaces_production(espace):
    chemins, ecrire = espace
    ecrire(rapport(2.3, 1.9))
    promote.promote(**chemins)
    chemins["modele"].write_bytes(b"modele-meilleur")
    ecrire(rapport(2.0, 1.5))
    assert promote.promote(**chemins) is True
    assert chemins["production"].read_bytes() == b"modele-meilleur"
    assert json.loads(chemins["meilleur"].read_text())["best_score"] == pytest.approx(3.5)


def test_worse_model_is_not_promoted(espace):
    chemins, ecrire = espace
    ecrire(rapport(2.3, 1.9))
    promote.promote(**chemins)
    chemins["modele"].write_bytes(b"modele-moins-bon")
    ecrire(rapport(3.0, 4.0))
    assert promote.promote(**chemins) is False
    assert chemins["production"].read_bytes() == b"modele-courant"
    assert json.loads(chemins["meilleur"].read_text())["best_score"] == pytest.approx(4.2)


def test_fresh_clone_without_production_model_gets_one(espace):
    """Clone neuf : best_metrics.json est dans Git mais pas production_model.joblib (seulement dans B2)."""
    chemins, ecrire = espace
    ecrire(rapport(2.3, 1.9))
    promote.promote(**chemins)
    meilleur_avant = chemins["meilleur"].read_text()
    chemins["production"].unlink()  # le clone n'a pas le modèle promu
    assert promote.promote(**chemins) is True  # même score : pas d'amélioration, mais le fichier est créé
    assert chemins["production"].read_bytes() == b"modele-courant"
    assert chemins["meilleur"].read_text() == meilleur_avant  # le meilleur score n'est pas touché


def test_existing_production_model_is_kept_when_score_is_not_better(espace):
    chemins, ecrire = espace
    ecrire(rapport(2.3, 1.9))
    promote.promote(**chemins)
    chemins["modele"].write_bytes(b"autre-modele")
    assert promote.promote(**chemins) is False  # même score, production présente : inchangée
    assert chemins["production"].read_bytes() == b"modele-courant"


def test_failed_quality_gate_is_never_promoted(espace):
    chemins, ecrire = espace
    ecrire(rapport(9.0, 9.0, statut="failed"))
    assert promote.promote(**chemins) is False
    assert not chemins["production"].exists()


def test_missing_files_are_ignored(tmp_path):
    assert (
        promote.promote(
            modele=tmp_path / "absent.joblib",
            production=tmp_path / "production_model.joblib",
            metriques=tmp_path / "absent.json",
            meilleur=tmp_path / "best_metrics.json",
        )
        is False
    )
