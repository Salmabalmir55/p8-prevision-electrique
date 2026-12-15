"""Promeut le modèle empaqueté en modèle de production s'il est meilleur que le précédent.

Le stage `package` produit à chaque exécution un nouveau `models/forecaster.joblib`. Ce script le
compare au meilleur modèle déjà promu (`reports/best_metrics.json`) :

- score = MAPE du modèle retenu à court terme + MAPE du modèle retenu à long terme (plus bas = mieux) ;
- si le nouveau score est strictement meilleur, le modèle est copié dans
  `models/production_model.joblib` et le meilleur score est mis à jour ;
- sinon le modèle de production reste en place : une régression n'est jamais servie ;
- exception : si `models/production_model.joblib` est absent (clone neuf : le fichier n'est pas dans
  Git, seulement dans le remote), le modèle courant est copié pour que l'API puisse démarrer ;
  `reports/best_metrics.json` n'est alors pas modifié.

C'est l'API qui sert `production_model.joblib` : promouvoir, c'est déployer.

Usage (depuis la racine du dépôt) : python -m scripts.promote
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.common import ROOT, md5_file

MODELE = ROOT / "models" / "forecaster.joblib"
PRODUCTION = ROOT / "models" / "production_model.joblib"
METRIQUES = ROOT / "reports" / "metrics.json"
MEILLEUR = ROOT / "reports" / "best_metrics.json"


def score(rapport: dict) -> float:
    """Somme des MAPE (%) des modèles retenus à court et à long terme : plus bas = meilleur."""
    retenus = rapport["selected"]
    return float(retenus["short"]["mape"]) + float(retenus["long"]["mape"])


def promote(
    modele: Path = MODELE,
    production: Path = PRODUCTION,
    metriques: Path = METRIQUES,
    meilleur: Path = MEILLEUR,
) -> bool:
    """Retourne True si le modèle a été promu en production."""
    if not modele.exists() or not metriques.exists():
        print("Aucun modèle ou métrique d'évaluation trouvé. Promotion ignorée.")
        return False
    rapport = json.loads(metriques.read_text(encoding="utf-8"))
    if rapport.get("status") != "passed":
        print("Contrôle qualité non validé : promotion refusée.")
        return False

    # Arrondi comme dans best_metrics.json : deux scores identiques ne comptent pas comme une amélioration.
    actuel = round(score(rapport), 6)
    precedent = None
    if meilleur.exists():
        precedent = float(json.loads(meilleur.read_text(encoding="utf-8"))["best_score"])
    print(f"Score actuel : {actuel:.4f} (somme des MAPE court + long terme)")
    print("Meilleur score précédent : " + ("aucun" if precedent is None else f"{precedent:.4f}"))

    if precedent is not None and actuel >= precedent:
        if not production.exists():
            production.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(modele, production)
            print(
                "Score non amélioré, mais aucun modèle de production n'existe dans ce dossier "
                f"(clone neuf) : {production.name} créé à partir du modèle courant."
            )
            return True
        print("Score non amélioré : le modèle de production reste inchangé.")
        return False

    production.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(modele, production)
    nouveau = {
        "best_score": actuel,
        "short": rapport["selected"]["short"],
        "long": rapport["selected"]["long"],
        "source_model": modele.relative_to(ROOT).as_posix() if modele.is_relative_to(ROOT) else modele.name,
        "production_md5": md5_file(production),
    }
    meilleur.parent.mkdir(parents=True, exist_ok=True)
    # Fins de ligne LF : mêmes empreintes DVC sous Windows et sous Linux.
    meilleur.write_text(json.dumps(nouveau, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Nouveau meilleur modèle promu en production : {production.name}")
    return True


if __name__ == "__main__":
    promote()
