# P8 — Prévision de la consommation électrique et déploiement multi-environnements

Projet de fin de module DevOps / MLOps (Pr. Soufiane HAMIDA, 2026-2027), sujet **P8 — Séries
temporelles et déploiement multi-environnements**.

Un énergéticien veut prévoir la consommation électrique journalière (en GWh). L'objectif du projet
n'est pas d'obtenir le meilleur modèle, mais une chaîne **reproductible, versionnée, containerisée
et automatisée**, déployée dans trois environnements (développement, préproduction, production),
qu'un tiers peut relancer depuis un clone du dépôt.

## Équipe

| Membre | Responsabilités principales |
|---|---|
| Salma | Données, DVC, MLflow, image Docker du pipeline, suivi des erreurs, Grafana |
| Houda | Modèles, évaluation, API FastAPI, image Docker de service, Prometheus, CI |

## Démarrage rapide (une seule chaîne de commandes)

Prérequis : Git et Docker Desktop (Docker Compose v2). Aucun autre outil n'est nécessaire.

```bash
git clone https://github.com/Salmabalmir55/p8-prevision-electrique.git
cd p8-prevision-electrique
cp .env.example .env          # Windows PowerShell : Copy-Item .env.example .env
# Ouvrir .env et renseigner GRAFANA_ADMIN_PASSWORD (le fichier n'est jamais versionné)
docker compose up --build -d
docker compose ps -a
```

Au premier démarrage, le service `pipeline` télécharge les données, entraîne les cinq modèles,
les compare et publie le modèle servi (quelques minutes). Les trois API démarrent ensuite : elles
attendent la fin réussie du pipeline. État attendu de `docker compose ps -a` : `mlflow`, `api-dev`,
`api-staging` et `api-prod` en *healthy*, `prometheus` et `grafana` en *Up*, `pipeline` en
*Exited (0)*.

Pour tout arrêter : `docker compose down`. Le déploiement par environnement, la promotion d'une
version et le retour arrière sont décrits dans [`docs/DEPLOIEMENT.md`](docs/DEPLOIEMENT.md).

### Adresses et ports

| Service | URL | Rôle |
|---|---|---|
| API dev | http://localhost:8001/docs | environnement de développement |
| API staging | http://localhost:8002/docs | préproduction |
| API prod | http://localhost:8003/docs | production |
| MLflow | http://localhost:5000 | suivi des expériences |
| Prometheus | http://localhost:9090 | métriques, cibles (`/targets`), alertes (`/alerts`) |
| Grafana | http://localhost:3000 | tableau de bord (utilisateur `admin`, mot de passe du `.env`) |

Les ports se changent dans `.env` (`DEV_PORT`, `STAGING_PORT`, `PROD_PORT`, `MLFLOW_PORT`,
`PROMETHEUS_PORT`, `GRAFANA_PORT`).

## Architecture

```mermaid
flowchart LR
    SRC[(Open Power System Data<br/>consommation journalière)] -->|dvc repro| PIPE
    subgraph PIPE[Pipeline DVC - service pipeline]
        direction LR
        D[download<br/>SHA-256] --> P[prepare<br/>contrôle qualité] --> T[train<br/>5 modèles] --> E[evaluate<br/>backtest] --> K[package<br/>modèle retenu]
    end
    T -. paramètres et métriques .-> ML[MLflow :5000]
    E -. métriques .-> ML
    K --> M[(models/forecaster.joblib)]
    M --> DEV[api-dev :8001<br/>APP_ENV=dev]
    M --> STG[api-staging :8002<br/>APP_ENV=staging]
    M --> PRD[api-prod :8003<br/>APP_ENV=prod]
    DEV -->|/metrics| PROM[Prometheus :9090<br/>5 règles d'alerte]
    STG -->|/metrics| PROM
    PRD -->|/metrics| PROM
    PROM --> GRA[Grafana :3000<br/>tableau de bord]
```

Les trois API utilisent **la même image Docker** ; seule la variable `APP_ENV` change leur
configuration (`configs/dev.yaml`, `configs/staging.yaml`, `configs/prod.yaml` : horizon par
défaut et maximal, niveau de journalisation, seuil d'alerte du MAPE).

| | dev | staging | prod |
|---|---|---|---|
| Horizon par défaut | 7 jours | 30 jours | 30 jours |
| Horizon maximal | 30 jours | 180 jours | 180 jours |
| Niveau de journalisation | debug | info | warning |
| Seuil d'alerte du MAPE glissant | 10 % | 3,5 % | 3,5 % |

## Pipeline et reproductibilité

Le pipeline est décrit dans `dvc.yaml` ; ses paramètres (URL et empreinte des données, modèles,
backtest, seuils de qualité) sont dans `params.yaml`.

| Étape | Rôle |
|---|---|
| `download` | télécharge le fichier brut et **refuse** un contenu dont l'empreinte SHA-256 diffère de la référence |
| `prepare` | tri chronologique, contrôle qualité (bornes, doublons, jours manquants), découpage 2006-2016 / 2017 |
| `train` | entraîne naïf, Ridge, ARIMA, Prophet et LSTM ; chaque exécution est tracée dans MLflow |
| `evaluate` | backtest à origine glissante (7 jours et 180 jours), sélection par horizon, contrôle qualité |
| `package` | empaquette le modèle retenu avec sa traçabilité (version, paramètres, performances) |

Rejouer le pipeline hors Docker (Python 3.11 ou 3.12) :

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
dvc repro
python -m pytest
```

`dvc repro` ne relance que les étapes dont une dépendance a changé. Les données brutes et les
modèles ne sont jamais dans Git : `dvc.lock` enregistre leurs empreintes.

## Résultats

Backtest sur 2017 (erreur MAPE, en %), seuils de qualité : 3,5 % à 7 jours et 5 % à 180 jours,
et le modèle retenu doit battre la référence naïve.

| Modèle | MAPE 7 jours | MAPE 180 jours |
|---|---|---|
| Naïf (saisonnalité 7 jours) | 4,04 | 9,04 |
| Ridge | 2,87 | 3,64 |
| ARIMA | 2,42 | 2,48 |
| **Prophet (retenu aux deux horizons)** | **2,30** | **1,89** |
| LSTM | 3,16 | 12,21 |

Le LSTM, bon à court terme, se dégrade à 180 jours : le pipeline le sait et ne le retient pas.

## API de prévision

| Route | Description |
|---|---|
| `GET /health` | sonde de vie |
| `GET /ready` | sonde de disponibilité (le modèle est chargé) |
| `GET /model` | modèles servis, performances de backtest, traçabilité |
| `POST /predict` | prévision à court terme (14 jours ou moins) ou long terme |
| `POST /observations` | compare une valeur réelle à la prévision mémorisée (erreur en %) |
| `GET /monitoring` | MAPE glissant, seuil et alerte |
| `GET /metrics` | métriques Prometheus |

Exemple (PowerShell) :

```powershell
Invoke-RestMethod -Method Post http://localhost:8003/predict -ContentType application/json -Body '{"horizon_days": 7}'
Invoke-RestMethod -Method Post http://localhost:8003/observations -ContentType application/json -Body '{"date": "2018-01-02", "consumption_gwh": 900}'
Invoke-RestMethod http://localhost:8003/monitoring
```

## Supervision

- **Prometheus** collecte `/metrics` des trois environnements toutes les 15 secondes (trafic,
  latence, prévisions servies, modèle chargé, MAPE glissant, seuil, observations reçues).
- **5 alertes** (`monitoring/alerts.yml`) : `ApiInjoignable`, `ModeleNonCharge`, `ErreursServeur`,
  `LatenceElevee`, `DegradationDuModele` (MAPE glissant au-dessus du seuil de l'environnement).
- **Grafana** charge automatiquement sa source de données et son tableau de bord
  (`monitoring/grafana/`), sans configuration manuelle.
- Le suivi des erreurs (`src/error_tracking.py`) mémorise les prévisions servies et calcule le MAPE
  sur une fenêtre glissante de 30 observations.

## Variables d'environnement

Copier `.env.example` en `.env` (jamais versionné). Valeurs par défaut sûres, sauf
`GRAFANA_ADMIN_PASSWORD`, obligatoire.

| Variable | Défaut | Rôle |
|---|---|---|
| `APP_ENV` | `dev` | environnement de l'API (`dev`, `staging`, `prod`), fixé par Compose |
| `GRAFANA_ADMIN_PASSWORD` | aucun | mot de passe de l'administrateur Grafana |
| `MLFLOW_TRACKING_URI` | vide | serveur MLflow hors Docker ; vide : suivi local dans `./mlruns` |
| `*_PORT` | voir ci-dessus | ports publiés |
| `IMAGE_TAG` | `local` | étiquette des images Docker |
| `HOST_UID`, `HOST_GID` | 999 | utilisateur du conteneur pipeline (Linux : résultat de `id -u` et `id -g`) |

## Tests et qualité

```bash
ruff check src tests
ruff format --check src tests
python -m pytest
```

Les tests couvrent la préparation des données, les modèles et le backtest, l'API des trois
environnements, le suivi des erreurs, les métriques, la configuration Prometheus et Grafana, et un
**test de validation du modèle** (seuils de performance, format des sorties, déterminisme,
comparaison à la référence naïve). Une intégration continue (GitHub Actions) exécute `ruff` et
`pytest` à chaque push et à chaque pull request vers `develop` ou `main`.

## Organisation du dépôt et démarche Git

```
src/          code du pipeline et de l'API
tests/        tests unitaires et de validation du modèle
configs/      configuration par environnement (dev, staging, prod)
monitoring/   Prometheus (collecte, alertes) et Grafana (provisioning, tableau de bord)
reports/      métriques et figures produites par le pipeline
requirements/ dépendances figées (api, train, dev)
```

- Branches : `main` (versions stables), `develop` (intégration), `feature/*` (une par sujet,
  créée depuis `develop`).
- Commits atomiques, au format `type(partie): action`.
- Chaque branche passe par une **pull request relue par l'autre membre** (grille : périmètre,
  fichiers, tests, preuves, cible), puis fusion par `merge`.

## Limites connues

- Les prévisions sont à lire comme des démonstrations : les données s'arrêtent au 31/12/2017 et les
  prévisions démarrent le 01/01/2018.
- Les prévisions et les observations du suivi des erreurs sont conservées **en mémoire** : elles
  sont perdues au redémarrage d'une API.
- Les API n'ont pas d'authentification (service interne, ports publiés pour la démonstration).
- Le LSTM n'est pas retenu à long terme (12,21 % de MAPE à 180 jours).
- Le jeu de test (2017) sert à la fois à choisir le modèle de chaque horizon et à valider le
  contrôle qualité : les MAPE annoncés sont donc légèrement optimistes (pas de jeu de validation
  séparé).
- Le remote DVC distant n'est pas encore configuré : le pipeline retélécharge la source publique
  et vérifie son empreinte SHA-256.

## Données et licences

- **Données** : consommation électrique journalière de l'Allemagne, Open Power System Data
  (ENTSO-E), agrégée par jour dans le dépôt `jenfly/opsd` (licence MIT, d'après `params.yaml`).
  Aucune donnée personnelle.
- **Code du projet** : licence MIT, voir `LICENSE`.
- **Images de base** : Python (`python:slim`), Prometheus (Apache 2.0) et Grafana (AGPL-3.0) sont
  utilisés sans modification.
