# Heart Disease Risk Prediction: End-to-End MLOps

[![ci-cd](https://github.com/shivam2003-dev/heart-disease-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/shivam2003-dev/heart-disease-mlops/actions/workflows/ci.yml)

**Author:** SHIVAM KUMAR (Student) · GitHub [shivam2003-dev](https://github.com/shivam2003-dev)

MLOps (AIMLCZG523) Assignment 01. This repo trains a classifier on the **UCI Heart Disease (Cleveland)** dataset, tracks the experiments in **MLflow**, and serves the model from a **FastAPI** app in a **Docker** image. The image is deployed with **Helm** to a local **Kubernetes (kind)** cluster behind an **Ingress**. **GitHub Actions** runs CI/CD, and **Prometheus + Grafana** handle monitoring.

🎥 **Video walkthrough:** https://youtu.be/TpHhHh6XtAA

![architecture](reports/figures/architecture.png)

| Item | Where |
|---|---|
| Dataset download script | `data/download_data.py` |
| Raw and cleaned data | `data/raw/heart_cleveland.csv`, `data/processed/heart_clean.csv` |
| Library code (cleaning, features, training, inference) | `src/heartml/` |
| Notebooks (EDA, training, inference) | `notebooks/` |
| Serving API | `api/` (FastAPI) |
| Unit tests | `tests/` (29 tests: pytest) |
| CI/CD | `.github/workflows/ci.yml` |
| Container | `Dockerfile`, `docker-compose.yml` |
| Kubernetes manifests and Helm chart | `k8s/`, `helm/heart-disease-api/` |
| GitOps (Argo CD Applications) | `argocd/` |
| Monitoring | `monitoring/` (Prometheus config, Grafana dashboard) |
| Screenshots | `screenshots/` |
| Report | `docs/REPORT.md`, `docs/MLOps_Assignment01_Report.docx` / `.pdf` |
| Video walkthrough | https://youtu.be/TpHhHh6XtAA |

---

## 1. Setup (clean machine)

Requires Python 3.11, Docker, and (for deployment) `kind`, `kubectl` and `helm`.

```bash
git clone https://github.com/shivam2003-dev/heart-disease-mlops.git
cd heart-disease-mlops
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions; same pins used by the Docker image
export PYTHONPATH=src:.
```

## 2. Data, EDA, training

```bash
python data/download_data.py             # fetches processed.cleveland.data from UCI -> data/raw/
python -m heartml.eda                    # figures -> reports/figures/
python -m heartml.train                  # 3 model families, grid search, MLflow tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5500    # browse runs
```

Training writes `models/heart_model.joblib`, which is the **complete sklearn Pipeline** (feature engineering, imputation, scaling, one-hot encoding and the model), plus `models/model_meta.json`. It also registers the model in the MLflow registry as `heart-disease-classifier`.

## 3. Tests and lint

```bash
ruff check . && ruff format --check .
pytest --cov=heartml --cov=api
```

## 4. Serve locally

```bash
uvicorn api.main:app --port 8000                 # or:
docker build -t heart-disease-api:1.0.0 .
docker run -p 8000:8000 heart-disease-api:1.0.0

curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @sample_input.json
# {"prediction":1,"label":"heart_disease","probability_disease":0.9946,"confidence":0.9946,"risk_band":"high"}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | One patient JSON in; returns `prediction`, `confidence`, `probability_disease`, `risk_band` |
| `POST /predict/batch` | Up to 500 records |
| `GET /health`, `GET /ready` | Liveness and readiness probes |
| `GET /model-info` | Model family, hyper-parameters, metrics, training timestamp |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Swagger UI |

Local monitoring stack: `docker compose up -d --build`. The API is on :8000, Prometheus on :9091 and Grafana on :3000.

## 5. Deploy to Kubernetes (kind)

```bash
./scripts/deploy_kind.sh        # creates the cluster, installs ingress-nginx and metrics-server,
                                # loads the image, runs helm install, deploys Prometheus + Grafana
python scripts/generate_traffic.py --url http://localhost:8088 --n 300
./scripts/teardown_kind.sh
```

The script uses its own kubeconfig (`.kube/kind-heart.yaml`) and does not touch your default kube context.

| Service | URL |
|---|---|
| API via Ingress | http://localhost:8088/docs |
| Prometheus | http://localhost:9093 |
| Grafana (anonymous viewer) | http://localhost:3030 |

Plain manifests are also in `k8s/app/` (`kubectl apply -f k8s/app/`). They include a `LoadBalancer` Service for cloud clusters (EKS/GKE/AKS). In the Helm chart, set `loadBalancer.enabled=true` to get the same.

## 6. GitOps with Argo CD

```bash
./scripts/deploy_argocd.sh      # installs Argo CD, hands the Helm release over to Argo CD
kubectl -n argocd port-forward svc/argocd-server 8443:443    # UI at https://localhost:8443 (user admin)
```

`argocd/heart-api-application.yaml` points Argo CD at `helm/heart-disease-api` on `main` in this repo, and `argocd/monitoring-application.yaml` points it at `k8s/monitoring`. Auto-sync is on, with `prune` and `selfHeal`. A commit to the chart rolls out to the cluster on its own, and any manual `kubectl` change is reverted to match git.

## 7. Results

| Model | CV ROC-AUC (5-fold) | Hold-out ROC-AUC | Hold-out accuracy |
|---|---|---|---|
| **Logistic Regression** (C=0.1, L2, balanced) | **0.923** | **0.882** | 0.787 |
| Random Forest (400 trees, depth 5, leaf 5) | 0.919 | 0.873 | 0.787 |
| Gradient Boosting (200 trees, lr 0.03, depth 3) | 0.916 | 0.848 | 0.820 |

The winner is chosen on cross-validated ROC-AUC, then refit on all 303 rows before packaging.
