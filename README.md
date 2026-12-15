# P8 — Prévision de la consommation électrique et déploiement multi-environnements

[![CI MLOps](https://github.com/Salmabalmir55/p8-prevision-electrique/actions/workflows/ci.yml/badge.svg)](https://github.com/Salmabalmir55/p8-prevision-electrique/actions/workflows/ci.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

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
        D[download<br/>SHA-256] --> P[prepare<br/>contrôle qualité] --> T[train<br/>5 modèles] --> E[evaluate<br/>backtest] --> K[package<br/>modèle retenu] --> R[promote<br/>meilleur modèle]
    end
    T -. paramètres et métriques .-> ML[MLflow :5000]
    E -. métriques .-> ML
    R --> M[(models/production_model.joblib)]
    PIPE <-->|dvc push / pull| B2[(Backblaze B2<br/>remote DVC)]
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
| `promote` | compare le nouveau modèle au meilleur modèle connu ; ne le copie dans `models/production_model.joblib` (celui que les API servent) que s'il est meilleur |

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

### Données et modèles partagés : DVC + Backblaze B2

Les fichiers volumineux (données, modèles) sont stockés dans un **bucket privé Backblaze B2**
(remote DVC `b2remote`, protocole S3) ; Git ne garde que leurs empreintes (`dvc.lock`). L'adresse du
bucket est dans `.dvc/config` (aucun secret). Les clés d'accès ne sont **jamais** dans le dépôt :
elles viennent de variables d'environnement (en CI, des secrets GitHub).

```powershell
$env:AWS_ACCESS_KEY_ID = "<keyID de la clé restreinte>"
$env:AWS_SECRET_ACCESS_KEY = "<applicationKey>"
$env:AWS_DEFAULT_REGION = "us-east-005"
$env:AWS_REQUEST_CHECKSUM_CALCULATION = "when_required"
$env:AWS_RESPONSE_CHECKSUM_VALIDATION = "when_required"
dvc pull          # récupère données et modèles à la version de dvc.lock
dvc push          # envoie les nouveaux artefacts (après dvc repro)
```

**Le démarrage à froid n'a pas besoin de ces clés** : `docker compose up --build -d` retélécharge la
source publique (empreinte SHA-256 vérifiée) et rejoue le pipeline. Le remote sert à partager
les artefacts entre membres et à la CI (`dvc pull` avant `dvc repro`), pas à démarrer le projet.

**Promotion du meilleur modèle** : à chaque `dvc repro`, l'étape `promote` calcule un score (MAPE
court terme + MAPE long terme du modèle retenu) et le compare à `reports/best_metrics.json`. Un
modèle moins bon n'est jamais servi : `models/production_model.joblib` reste celui du meilleur score.

## Résultats

Backtest sur 2017 (erreur MAPE, en %), seuils de qualité : 3,5 % à 7 jours et 5 % à 180 jours,
et le modèle retenu doit battre la référence naïve.

| Modèle | MAPE 7 jours | MAPE 180 jours |
|---|---|---|
| Naïf (saisonnalité 7 jours) | 4,04 | 9,04 |
| Ridge | 2,87 | 3,64 |
| ARIMA | 2,42 | 2,49 |
| **Prophet (retenu aux deux horizons)** | **2,30** | **1,89** |
| LSTM | 3,20 | 14,32 |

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

Pour protéger l'écriture, définir `API_KEY` dans `.env` (voir `.env.example`) puis relancer
`docker compose up -d` ; ajouter ensuite `-Headers @{ "X-API-Key" = $env:API_KEY }` aux appels
`/predict` et `/observations`.

## Supervision

- **Prometheus** collecte `/metrics` des trois environnements toutes les 15 secondes (trafic,
  latence, prévisions servies, modèle chargé, MAPE glissant, seuil, observations reçues).
- **5 alertes** (`monitoring/alerts.yml`) : `ApiInjoignable`, `ModeleNonCharge`, `ErreursServeur`,
  `LatenceElevee`, `DegradationDuModele` (MAPE glissant au-dessus du seuil de l'environnement).
- **Grafana** charge automatiquement sa source de données et son tableau de bord
  (`monitoring/grafana/`), sans configuration manuelle.
- Le suivi des erreurs (`src/error_tracking.py`) mémorise les prévisions servies et calcule le MAPE
  sur une fenêtre glissante de 30 observations.

### Captures

Environnement local complet (`docker compose up --build -d`) : trois APIs (dev, staging, prod),
Prometheus, Grafana et MLflow.

**Tableau de bord Grafana** : trafic, latence p95, MAPE glissant et seuils d'alerte pour chaque
environnement.

![Tableau de bord Grafana](docs/images/grafana-dashboard.png)

La version du modèle servie par chaque environnement est exposée par la métrique
`forecast_model_info` :

![Version du modèle servie](docs/images/grafana-version.png)

**Prometheus** : les trois APIs sont collectées (`/targets`) et les cinq règles d'alerte sont
chargées (`/alerts`).

![Cibles Prometheus](docs/images/prometheus-targets.png)

![Alertes Prometheus](docs/images/prometheus-alerts.png)

**MLflow** : un run par exécution du pipeline, avec paramètres, métriques et artefacts de chaque
modèle.

![Expériences MLflow](docs/images/mlflow-runs.png)

## Variables d'environnement

Copier `.env.example` en `.env` (jamais versionné). Valeurs par défaut sûres, sauf
`GRAFANA_ADMIN_PASSWORD`, obligatoire.

| Variable | Défaut | Rôle |
|---|---|---|
| `APP_ENV` | `dev` | environnement de l'API (`dev`, `staging`, `prod`), fixé par Compose |
| `GRAFANA_ADMIN_PASSWORD` | aucun | mot de passe de l'administrateur Grafana |
| `MLFLOW_TRACKING_URI` | vide | serveur MLflow hors Docker ; vide : suivi local dans `./mlruns` |
| `*_PORT` | voir ci-dessus | ports publiés |
| `API_KEY` | vide | facultative : si définie, `POST /predict` et `POST /observations` exigent `X-API-Key` |
| `ERROR_STATE_DIR` | `/state` (Compose) | dossier où le suivi des erreurs est enregistré ; sans valeur, en mémoire |
| `IMAGE_TAG` | `local` | étiquette des images Docker |
| `HOST_UID`, `HOST_GID` | 999 | utilisateur du conteneur pipeline (Linux : résultat de `id -u` et `id -g`) |

## Tests et qualité

```bash
ruff check src tests scripts
ruff format --check src tests scripts
python -m pytest
```

Les tests couvrent la préparation des données, les modèles et le backtest, l'API des trois
environnements, le suivi des erreurs, les métriques, la configuration Prometheus et Grafana, et un
**test de validation du modèle** (seuils de performance, format des sorties, déterminisme,
comparaison à la référence naïve). Une intégration continue (GitHub Actions) exécute `ruff`, `pytest`,
la construction des images, un audit des dépendances (`pip-audit`) et une analyse Trivy à chaque push
et à chaque pull request vers `develop` ou `main`. Le workflow `Promotion des images` publie l'image
et la promeut en staging puis en production avec approbation (voir `docs/DEPLOIEMENT.md`).

## Organisation du dépôt et démarche Git

```
src/          code du pipeline et de l'API
tests/        tests unitaires et de validation du modèle
configs/      configuration par environnement (dev, staging, prod)
docs/         guide de déploiement et captures de la supervision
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
- Le suivi des erreurs est enregistré dans un volume Docker (`api_state`) : il survit au redémarrage
  d'une API, mais pas à la suppression du volume (`docker compose down -v`).
- L'authentification est **facultative** : sans `API_KEY`, les API sont ouvertes (démonstration) ;
  avec `API_KEY`, `POST /predict` et `POST /observations` exigent l'en-tête `X-API-Key`. Il n'y a pas
  de gestion d'utilisateurs ni de chiffrement TLS (à placer derrière un proxy).
- Le jeu de test (2017) sert à la fois à choisir le modèle de chaque horizon et à valider le
  contrôle qualité : les MAPE annoncés sont donc légèrement optimistes (pas de jeu de validation
  séparé).
- Le LSTM n'est pas retenu à long terme et n'est pas reproductible à l'identique d'une machine à
  l'autre (MAPE à 180 jours : 12,2 % sous Windows, 13,4 % sous Linux en CI, 14,3 % dans Docker) ;
  le modèle servi n'est pas concerné.
- Les artefacts du remote B2 sont envoyés à la main (`dvc push`) par celui qui commite un nouveau
  `dvc.lock` ; la CI vérifie qu'ils sont bien présents (`dvc pull`) mais n'en publie pas.

## Données et licences

- **Données** : consommation électrique journalière de l'Allemagne, Open Power System Data
  (ENTSO-E), agrégée par jour dans le dépôt `jenfly/opsd` (licence MIT, d'après `params.yaml`).
  Aucune donnée personnelle.
- **Code du projet** : licence MIT, voir `LICENSE`.
- **Images de base** : Python (`python:slim`), Prometheus (Apache 2.0) et Grafana (AGPL-3.0) sont
  utilisés sans modification.
