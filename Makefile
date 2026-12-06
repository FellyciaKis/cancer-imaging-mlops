# Raccourcis du projet. Venv attendu : .venv (source .venv/bin/activate)
PY  ?= .venv/bin/python
DVC ?= .venv/bin/dvc
DSN ?= postgresql://cancer:cancer_pwd@localhost:5433/cancerdb
API ?= http://localhost:8081/api

.PHONY: help install up down test validate repro metrics push pull reference monitor

help:
	@echo "make install    - dépendances MLOps (dvc, pytest...)"
	@echo "make up / down  - démarrer / arrêter la pile Docker"
	@echo "make test       - tests API + pipeline"
	@echo "make validate   - valider les données (sans entraîner)"
	@echo "make repro      - pipeline DVC : validation, entraînement, métriques"
	@echo "make metrics    - afficher les métriques du modèle"
	@echo "make push/pull  - envoyer / récupérer données et modèle (DVC)"
	@echo "make reference  - enregistrer la distribution de référence (API démarrée)"
	@echo "make monitor    - rapport de dérive reports/drift.html"

install:
	$(PY) -m pip install -r requirements-mlops.txt

up:
	docker compose up -d --build --wait

down:
	docker compose down

test:
	cd backend && ../$(PY) -m pytest -q
	$(PY) -m pytest -q tests

validate:
	$(PY) pipeline/validate_data.py --dsn "$(DSN)" --root .

repro:
	$(DVC) repro

metrics:
	$(DVC) metrics show

push:
	$(DVC) push

pull:
	$(DVC) pull

reference:
	$(PY) monitoring/make_reference.py --dsn "$(DSN)" --api "$(API)"

monitor:
	$(PY) monitoring/drift_report.py --dsn "$(DSN)"
