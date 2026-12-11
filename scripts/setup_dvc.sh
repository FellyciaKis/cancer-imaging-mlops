#!/usr/bin/env bash
# Initialise DVC dans le dépôt : versionne data/processed et pousse vers un stockage local.
# À lancer UNE fois, depuis la racine du dépôt, avec le venv activé.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q "dvc>=3,<4" pytest numpy requests

# 1) .gitignore : DVC refuse de suivre un chemin ignoré par Git.
touch .gitignore
sed -i '/^data\/$/d;/^models\/$/d' .gitignore
for line in "data/raw/*" "!data/raw/matched_ids.txt" "data/external/" "models_backup/" \
            "reports/drift.html" "reports/drift.json"; do
  grep -qxF "$line" .gitignore || echo "$line" >> .gitignore
done

# 2) Sauvegarde du modèle actuel (DVC supprime models/ avant de réentraîner).
if [ -d models ] && [ ! -d models_backup ]; then cp -r models models_backup; fi

# 3) Initialisation DVC + stockage distant local.
[ -d .dvc ] || dvc init
STORE="${DVC_STORAGE:-$HOME/dvc-storage/cancer}"
mkdir -p "$STORE"
dvc remote add -f -d local "$STORE"
dvc config core.autostage true

# 4) Versionnement des données et premier envoi.
dvc add data/processed
dvc push

echo
echo "DVC prêt. Stockage distant : $STORE"
echo "Étape suivante : make validate   puis   make repro"
