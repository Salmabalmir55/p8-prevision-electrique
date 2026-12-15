# Guide de déploiement multi-environnements

Ce guide décrit comment déployer, promouvoir et annuler une version de l'API de prévision dans les
trois environnements (`dev`, `staging`, `prod`) avec Docker Compose.

## Principe

- **Une seule image** pour les trois environnements : `p8-energy-api:<IMAGE_TAG>`. Seule la variable
  `APP_ENV` (fixée dans `docker-compose.yml`) change la configuration lue dans `configs/<env>.yaml`
  (horizons, journalisation, seuil d'alerte).
- **Une version = une étiquette d'image** (`IMAGE_TAG`). Promouvoir une version, c'est démarrer les
  environnements suivants avec la **même étiquette** ; annuler, c'est redémarrer avec l'étiquette
  précédente.
- Le modèle n'est pas dans l'image : le dossier `models/` est monté en lecture seule. Il est produit
  par le service `pipeline` (`dvc repro`). Les API servent `models/production_model.joblib`, le
  **meilleur modèle promu** par l'étape `promote` : un modèle moins bon n'est jamais servi.

| Environnement | Service Compose | Port | Rôle |
|---|---|---|---|
| dev | `api-dev` | 8001 | essais, journaux détaillés |
| staging | `api-staging` | 8002 | validation avant production |
| prod | `api-prod` | 8003 | service final |

## Premier déploiement (pile complète)

```powershell
Copy-Item .env.example .env      # puis renseigner GRAFANA_ADMIN_PASSWORD dans .env
docker compose up --build -d
docker compose ps -a
```

Attendu : `mlflow` et les trois API *healthy*, `pipeline` *Exited (0)*, `prometheus` et `grafana`
*Up*.

## Déployer une nouvelle version

Exemple pour la version `1.0.1` (PowerShell ; sous Linux/macOS : `IMAGE_TAG=1.0.1 docker compose …`).

1. Construire l'image :
```powershell
$env:IMAGE_TAG = "1.0.1"
docker compose build api-dev
```
2. **Déployer en dev**, puis vérifier :
```powershell
docker compose up -d --no-deps api-dev
Invoke-RestMethod http://localhost:8001/ready
```
3. **Promouvoir en staging** avec la même étiquette, puis vérifier :
```powershell
docker compose up -d --no-deps api-staging
Invoke-RestMethod http://localhost:8002/ready
```
4. Valider en staging (prévision, observation, tableau de bord Grafana), puis **promouvoir en prod** :
```powershell
docker compose up -d --no-deps api-prod
Invoke-RestMethod http://localhost:8003/ready
```

`--no-deps` redémarre uniquement le service demandé : les autres environnements et le pipeline
restent en place. Chaque réponse `/ready` doit afficher `status : ready`, le bon `environment` et la
`model_version` attendue.

## Promotion automatisée (GitHub Actions)

Le workflow `Promotion des images` (`.github/workflows/promotion.yml`) automatise la promotion de
l'image de service. Il se lance à la pose d'une étiquette `vX.Y.Z` ou à la main (onglet Actions,
« Run workflow », version à saisir) :

1. **publier** : construit l'image `api` et la publie dans GitHub Container Registry sous
   `ghcr.io/<propriétaire>/p8-api`, avec deux étiquettes : la version et `sha-<commit>` ;
2. **staging** (environnement GitHub `staging`) : démarre l'image publiée avec `APP_ENV=staging`,
   vérifie `/health`, puis ajoute l'étiquette `staging` ;
3. **production** (environnement GitHub `production`) : attend l'**approbation d'un relecteur**, puis
   ajoute l'étiquette `production`.

Réglage unique dans GitHub : *Settings → Environments → New environment* `production`, cocher
*Required reviewers* et choisir le second membre de l'équipe. Sans ce réglage, la promotion en
production n'attend aucune approbation.

Récupérer une version promue sur la machine qui exécute Docker Compose :

```powershell
docker pull ghcr.io/<propriétaire>/p8-api:1.0.0
docker tag ghcr.io/<propriétaire>/p8-api:1.0.0 p8-energy-api:1.0.0
$env:IMAGE_TAG = "1.0.0"
docker compose up -d --no-deps api-prod
```

Le workflow promeut des **images** ; il ne se connecte à aucun serveur. Le démarrage des conteneurs
reste l'étape ci-dessus, exécutée par une personne. La CI étiquette aussi chaque image par le commit
(`p8-api:<sha>`) : une image en production se relie toujours à un commit précis.

## Retour arrière

Si la nouvelle version se comporte mal (sonde `/ready` en échec, alerte `ApiInjoignable` ou
`ErreursServeur` dans Prometheus), redémarrer l'environnement avec l'étiquette précédente :

```powershell
$env:IMAGE_TAG = "1.0.0"
docker compose up -d --no-deps api-prod
Invoke-RestMethod http://localhost:8003/ready
docker inspect --format '{{.Config.Image}}' p8-energy-api-prod-1   # attendu : p8-energy-api:1.0.0
```

L'ancienne image doit exister sur la machine : la lister avec `docker images p8-energy-api`. Il
est donc conseillé de **ne pas supprimer l'image d'une version tant que la suivante n'est pas validée
en production**.

> Testé sur ce dépôt : déploiement de `1.0.0` en production, promotion vers `1.0.1`, puis retour à
> `1.0.0` ; l'API répond `ready` à chaque étape et `docker inspect` confirme l'image utilisée.

### Retour arrière du modèle (et non de l'image)

Le modèle servi est versionné par DVC : son empreinte est dans `dvc.lock` (Git), son contenu dans le
remote B2. Pour servir un modèle plus ancien :

```powershell
git log --oneline -- dvc.lock                    # trouver le commit du modèle voulu
git checkout <commit> -- dvc.lock                # dvc.lock tel qu'il était à ce moment
dvc pull models/production_model.joblib          # restaure ce modèle depuis le remote
docker compose restart api-dev api-staging api-prod
git checkout HEAD -- dvc.lock                    # remet le dvc.lock courant (rien à commiter)
```

Vérifier ensuite `/model` : le champ `model_version` doit être celui de l'ancien modèle.

## Vérifier un environnement

| Contrôle | Commande ou page |
|---|---|
| État des conteneurs | `docker compose ps -a` |
| Vie et disponibilité | `GET /health`, `GET /ready` |
| Modèle servi | `GET /model` |
| Seuil d'alerte de l'environnement | `GET /monitoring` (`alert_threshold_percent`) |
| Cibles collectées | http://localhost:9090/targets |
| Alertes | http://localhost:9090/alerts |
| Tableau de bord | http://localhost:3000 |

## Problèmes fréquents

| Symptôme | Cause et solution |
|---|---|
| `required variable GRAFANA_ADMIN_PASSWORD is missing` | créer `.env` à partir de `.env.example` et renseigner le mot de passe |
| Connexion Grafana refusée alors que le mot de passe est bon | Grafana ne lit le mot de passe qu'à la première création de son volume : `docker compose down`, `docker volume rm p8-energy_grafana_data`, puis `docker compose up -d` |
| Un port répond avec le mauvais environnement | un `uvicorn` local occupe le port : l'arrêter (`Get-NetTCPConnection -LocalPort 8001`) |
| `port is already allocated` | changer le port dans `.env` ou arrêter le programme qui l'utilise |
| L'API reste `starting` | le pipeline n'a pas fini : `docker compose logs pipeline` |
| Pipeline modifie `dvc.lock` et `reports/` | `git restore dvc.lock reports` avant de commiter |
