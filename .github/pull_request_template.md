## What
Ce qui change, en une seule chose.

## Why
Pourquoi, et l'issue concernée (`closes #n`).

## How to test
```
ruff check src tests
python -m pytest
docker compose up --build -d
```

## Proof
Résultats, captures Prometheus / Grafana ou métriques avant / après sur le même jeu de test.

## Checklist
- [ ] Les tests passent
- [ ] Ni `data/`, ni `models/`, ni secret, ni fichier `.env` dans les fichiers modifiés
- [ ] La PR vise `develop`
- [ ] Les commits suivent `type(partie): action`
