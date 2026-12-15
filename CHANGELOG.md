# Journal des versions

Format inspiré de *Keep a Changelog* ; versions numérotées selon SemVer.

## [1.0.0] — 2026-12

### Ajouté
- Pipeline DVC en six étapes (téléchargement vérifié, préparation, entraînement, évaluation,
  empaquetage, promotion) et remote Backblaze B2.
- Cinq modèles (naïf, Ridge, ARIMA, Prophet, LSTM), backtest à origine glissante, contrôle qualité,
  suivi MLflow ; promotion du meilleur modèle par score (MAPE court + long terme).
- API FastAPI pour trois environnements (dev, staging, prod) à partir d'une seule image Docker.
- Suivi des erreurs de prévision (MAPE glissant), enregistré dans un volume ; clé d'API facultative.
- Supervision Prometheus (5 alertes) et tableau de bord Grafana provisionné.
- CI (qualité, tests, images, audit des dépendances, analyse Trivy), rapport CML sur chaque pull
  request, workflow de promotion des images (publication, staging, production avec approbation).

### Limites connues
Voir la section « Limites connues » du README.
