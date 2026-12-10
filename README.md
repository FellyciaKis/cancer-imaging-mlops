# DermaScope — classification de lésions cutanées (projet MLOps)

Outil **pédagogique** d'aide à la réflexion : un CNN (MobileNetV3-Small) estime un score de suspicion sur une image dermoscopique et affiche une carte Grad-CAM. **Ce n'est pas un dispositif médical** et il ne remplace pas l'examen d'un dermatologue.

## Chaîne MLOps

```
données ISIC ──► PostgreSQL ──► validation ──► entraînement ──► métriques
 (ingest/)         (db/)      (pipeline/)    (training/)      (reports/)
                                                  │
                          modèle versionné (DVC) ─┴─► API FastAPI + Nginx (Docker Compose)
                                                         │
                       prédictions journalisées ◄────────┘
                                │
                         monitoring/drift_report.py  (PSI, KS)
```

| Brique | Où | Rôle |
|---|---|---|
| Base PostgreSQL | `db/init.sql` | patients, images, modèles, prédictions |
| Ingestion | `ingest/` | échantillon apparié par institution, découpage par patient 70/15/15 |
| Validation | `pipeline/validate_data.py` | bloque le pipeline si fuite patient, doublons, classe absente, fichiers manquants |
| Entraînement | `training/train.py` | MLflow, porte qualité (AUC minimale), seuils standard et dépistage |
| Pipeline DVC | `dvc.yaml`, `params.yaml` | `validate → train → evaluate`, données et modèle versionnés |
| API | `backend/` | `/predict`, `/health`, `/model-info`, Grad-CAM |
| Interface | `frontend/` | rapport explicatif, conseils par niveau de score |
| CI | `.github/workflows/ci.yml`, `pipeline.yml` | tests, build Docker, smoke tests, graphe DVC |
| CD | `.github/workflows/release.yml` | à chaque tag `v*` : images sur GHCR + Release GitHub |
| Monitoring | `monitoring/` | dérive des scores en production vs référence |

## Démarrage

```bash
source .venv/bin/activate
make install            # dépendances MLOps
docker compose up -d --wait
```

Interface : http://localhost:8081 — API : http://localhost:8001/docs

## Pipeline DVC

Première fois : `bash scripts/setup_dvc.sh` (initialise DVC, versionne `data/processed`, stockage distant local).

```bash
make validate   # contrôle des données seul
make repro      # validation -> entraînement -> métriques
make metrics    # affiche reports/metrics.json
dvc metrics diff   # compare deux versions du modèle
make push       # envoie données + modèle vers le stockage DVC
make pull       # les récupère sur une autre machine
```

Les hyperparamètres sont dans `params.yaml` ; modifier une valeur relance uniquement les étapes concernées.
Le stockage distant par défaut est un dossier local (`~/dvc-storage/cancer`). Pour un stockage partagé : `dvc remote modify local url gdrive://...` (ou S3, DagsHub).

## Tests

```bash
make test       # tests de l'API (backend/) + validation, monitoring, métriques (tests/)
```

## Monitoring

```bash
make reference  # une fois par nouveau modèle (API démarrée) : scores de référence sur la validation
make monitor    # génère reports/drift.html à partir de la table prediction
```

Le rapport compare la distribution des scores en production à la référence (PSI, Kolmogorov-Smirnov) et le taux de cas au-dessus du seuil de dépistage. Les images envoyées n'ont pas de vérité terrain : une dérive signale un changement de population ou de qualité d'image, pas une baisse mesurée de performance.

## Versions et déploiement

Flux Git : `feature/*` → `develop` → `main`, puis tag.

```bash
git tag -a v1.1.0 -m "Pipeline DVC, validation, monitoring, CD"
git push origin v1.1.0      # déclenche release.yml
```

Images publiées : `ghcr.io/<propriétaire>/cancer-backend` et `cancer-frontend`.

## Limites connues

- Données : ISIC 2020, échantillon apparié par institution ; peu de peaux foncées dans les données d'origine, donc performance possiblement moindre.
- Le score (0 à 1) n'est **pas** une probabilité calibrée.
- La validation externe (HAM10000) montre une baisse de performance hors distribution d'entraînement.
- Les identifiants de `docker-compose.yml` et `params.yaml` sont des identifiants de développement.
