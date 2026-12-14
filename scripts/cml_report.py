"""Rapport Markdown publié par CML dans la pull request.

Contenu : statut du contrôle qualité, modèles retenus, comparaison des cinq modèles et
différence de métriques avec la branche de référence. Texte et tableaux uniquement : le
serveur d'images de CML n'accepte plus les envois.

Usage (depuis la racine du dépôt) : python -m scripts.cml_report [référence Git, ex. origin/develop]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.common import ROOT

AUCUNE_DIFFERENCE = "_Comparaison indisponible : la référence ne contient pas de métriques DVC._"


def charger(chemin: Path) -> dict:
    """Contenu JSON d'un fichier, ou dictionnaire vide s'il n'existe pas."""
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}


def diff_metriques(reference: str, cwd: Path = ROOT) -> str:
    """Tableau Markdown de `dvc metrics diff`, ou un message si la comparaison est impossible."""
    try:
        resultat = subprocess.run(
            ["dvc", "metrics", "diff", reference, "--md", "--precision", "3"],
            capture_output=True,
            text=True,
            check=False,
            cwd=cwd,
        )
    except FileNotFoundError:  # dvc n'est pas installé
        return AUCUNE_DIFFERENCE
    tableau = resultat.stdout.strip()
    return tableau if resultat.returncode == 0 and tableau else AUCUNE_DIFFERENCE


def construire_rapport(metriques: dict, qualite: dict, comparaison: str, reference: str) -> str:
    lignes = ["# Rapport CML — prévision de consommation électrique", ""]

    if not metriques:
        lignes += ["**Aucune métrique disponible** : l'étape `evaluate` n'a pas produit `metrics.json`.", ""]
    else:
        statut = "validé" if metriques.get("status") == "passed" else "REFUSÉ"
        lignes += [f"**Contrôle qualité : {statut}**", ""]
        for echec in metriques.get("failures", []):
            lignes.append(f"- {echec}")
        if metriques.get("failures"):
            lignes.append("")

        lignes += [
            "## Modèles retenus (backtest à origine glissante)",
            "",
            "| Horizon | Modèle | MAE (GWh) | RMSE (GWh) | MAPE (%) | Origines |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for horizon, nom in (("short", "Court terme"), ("long", "Long terme")):
            m = metriques.get("selected", {}).get(horizon)
            if m:
                lignes.append(
                    f"| {nom} | {m['model']} | {m['mae']:.2f} | {m['rmse']:.2f} "
                    f"| {m['mape']:.2f} | {m['n_origins']} |"
                )

        seuils = metriques.get("thresholds", {})
        lignes += [
            "",
            f"Seuils de mise en service : MAPE ≤ {seuils.get('max_mape_short')} % (court terme)"
            f" et ≤ {seuils.get('max_mape_long')} % (long terme).",
            "",
            "## Les cinq modèles (MAPE en %)",
            "",
            "| Modèle | Court terme | Long terme |",
            "|---|---:|---:|",
        ]
        for nom, perf in metriques.get("models", {}).items():
            lignes.append(f"| {nom} | {perf['short']['mape']:.2f} | {perf['long']['mape']:.2f} |")

    lignes += ["", f"## Comparaison avec `{reference}`", "", comparaison]

    if qualite:
        lignes += [
            "",
            "## Données",
            "",
            f"- Période : {qualite.get('start')} → {qualite.get('end')} ({qualite.get('days')} jours)",
            f"- Entraînement : {qualite.get('train_days')} jours ; test : {qualite.get('test_days')} jours",
            f"- Valeurs hors bornes : {qualite.get('out_of_range_values')} ;"
            f" jours interpolés : {qualite.get('interpolated_days')}",
        ]
    return "\n".join(lignes) + "\n"


def main(reference: str = "origin/develop", racine: Path = ROOT) -> Path:
    rapport = construire_rapport(
        charger(racine / "reports" / "metrics.json"),
        charger(racine / "reports" / "data_quality.json"),
        diff_metriques(reference, racine),
        reference,
    )
    sortie = racine / "reports" / "cml_report.md"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(rapport, encoding="utf-8", newline="\n")
    print(f"Rapport écrit dans {sortie}")
    return sortie


if __name__ == "__main__":
    main(*sys.argv[1:2])
