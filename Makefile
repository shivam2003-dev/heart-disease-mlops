PY ?= python
export PYTHONPATH := src:.

.PHONY: setup data eda train test lint serve docker-build docker-run compose-up kind-deploy kind-down mlflow-ui traffic

setup:            ## create venv + install pinned deps
	$(PY) -m venv .venv && .venv/bin/pip install -r requirements.txt
data:             ## download UCI dataset
	$(PY) data/download_data.py
eda:
	$(PY) -m heartml.eda
train:            ## grid-search LR / RF / GB with MLflow tracking
	$(PY) -m heartml.train
test:
	$(PY) -m pytest --cov=heartml --cov=api
lint:
	ruff check . && ruff format --check .
serve:
	uvicorn api.main:app --reload --port 8000
mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5500
docker-build:
	docker build -t heart-disease-api:1.0.0 .
docker-run:
	docker run --rm -p 8000:8000 heart-disease-api:1.0.0
compose-up:
	docker compose up -d --build
kind-deploy:
	./scripts/deploy_kind.sh
kind-down:
	./scripts/teardown_kind.sh
traffic:
	$(PY) scripts/generate_traffic.py --url http://localhost:8088 --n 300
