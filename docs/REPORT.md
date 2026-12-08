---
title: "MLOps Assignment 01: Heart Disease Risk Prediction, from EDA to a Monitored Kubernetes API"
subtitle: "Machine Learning Operations (AIMLCZG523)"
author: "SHIVAM KUMAR · Student · GitHub: shivam2003-dev"
date: "December 2026"
---

- **Code repository:** <https://github.com/shivam2003-dev/heart-disease-mlops>
- **Video walkthrough:** <https://youtu.be/TpHhHh6XtAA>
- **CI/CD runs:** <https://github.com/shivam2003-dev/heart-disease-mlops/actions>
- **API access:** local Kubernetes (kind) Ingress at `http://localhost:8088` (see §2 for setup and §9 for deployment)

# 1. Problem and approach

The task is to predict whether a patient has heart disease from 13 routine clinical measurements, and to ship that model as a reproducible, tested, containerised and monitored web service. I treated this as a small production system, not only a modelling exercise. Three design decisions shape the rest of the work:

1. **One pipeline object from training to serving.** All feature engineering, imputation, scaling and encoding live inside a single scikit-learn `Pipeline`. That same object is cross-validated, logged to MLflow, saved with joblib and loaded by the API. Training and serving therefore cannot drift apart.
2. **Every experiment is recorded.** Each hyper-parameter candidate becomes its own MLflow run (182 runs across two full trainings). Model choice is a documented, queryable decision, not a guess.
3. **The pipeline gates itself.** CI fails on lint errors, failing tests, a model below a quality threshold (CV ROC-AUC < 0.85), a container that does not answer `/predict` correctly, or invalid Kubernetes manifests.

# 2. Setup and installation instructions

Requirements: Python 3.11, Docker, and for deployment `kind` (a local Kubernetes cluster that runs in Docker, like Minikube or Docker Desktop Kubernetes), `kubectl` and `helm`.

```bash
git clone https://github.com/shivam2003-dev/heart-disease-mlops.git && cd heart-disease-mlops
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && export PYTHONPATH=src:.

python data/download_data.py        # 1. get the data
python -m heartml.eda               # 2. EDA figures -> reports/figures/
python -m heartml.train             # 3. train + tune + log to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5500
pytest && ruff check .              # 4. tests + lint

docker build -t heart-disease-api:1.0.0 .            # 5. container
docker run -p 8000:8000 heart-disease-api:1.0.0
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @sample_input.json

./scripts/deploy_kind.sh            # 6. Kubernetes + Ingress + Prometheus + Grafana
./scripts/deploy_argocd.sh          # 7. hand deployment over to Argo CD (GitOps)
```

# 3. Data acquisition and cleaning

**Source:** UCI Machine Learning Repository, *Heart Disease*, file `processed.cleveland.data` (303 patients, 13 features and a severity label `num` from 0 to 4). `data/download_data.py` downloads the file, records its SHA-256, applies the UCI column names, converts the `?` markers to NaN and writes `data/raw/heart_cleveland.csv`. CI runs the same script and falls back to the committed copy if UCI is unreachable.

Cleaning (`heartml.data.clean`):

| Step | Detail |
|---|---|
| Target | `num > 0` becomes `target = 1` (disease present). Severity grades 1 to 4 are merged because the business question is binary risk. |
| Missing values | Only `ca` (4 rows) and `thal` (2 rows). They are **not** imputed during cleaning. Imputation is fitted inside the model pipeline on the training folds only, which avoids leakage. |
| Duplicates | Dropped (none in Cleveland; the step stays for robustness). |
| Range checks | Physiologically impossible vitals (for example cholesterol > 700 or age > 100) become NaN and are imputed later. Unit tests cover this. |
| Types | All coded categoricals are cast to numeric. Strings are rejected at the API layer by Pydantic. |

The cleaned dataset is saved to `data/processed/heart_clean.csv`.

# 4. Exploratory data analysis

All figures come from `python -m heartml.eda` (also run in `notebooks/01_eda.ipynb` and in CI), so they are regenerated exactly on every run.

![Class balance: 164 without disease (54 %) and 139 with disease (46 %)](../reports/figures/eda_class_balance.png){width=95%}

The classes are close to balanced (54/46), so I used **stratified** splits and folds rather than resampling. For Logistic Regression, `class_weight="balanced"` was added as a tunable option.

![Numeric distributions by class](../reports/figures/eda_numeric_hist.png){width=100%}

![Correlation heatmap](../reports/figures/eda_correlation.png){width=62%}

![Disease rate by categorical feature](../reports/figures/eda_categorical_rates.png){width=100%}

**Findings that shaped the features:**

* The strongest single signals are `thal` (reversible defect: about 76 % disease rate), `ca` (number of vessels coloured), `exang`, `oldpeak`, low `thalach`, and *asymptomatic* chest pain (`cp = 4`: about 73 % disease rate, which is counter-intuitive but well known for this dataset).
* `chol` and `fbs` are almost uninformative on their own (|r| < 0.1 with the target).
* `thalach` (max heart rate) falls with age, so the raw value mixes up an age effect with an ischaemia effect.
* `cp`, `thal`, `slope` and `restecg` are **nominal** codes, so ordinal treatment would be wrong.
* The boxplots show a few high cholesterol (564) and `oldpeak` values. They are plausible clinically and were kept.

# 5. Feature engineering and model development

## 5.1 Features

A custom transformer, `ClinicalFeatures`, adds four derived features. It sits inside the pipeline, so the API only needs the 13 raw inputs:

| Feature | Definition | Rationale |
|---|---|---|
| `hr_reserve_pct` | `thalach / (220 − age) × 100` | Age-adjusted chronotropic response. A low % of predicted max HR is an ischaemia marker. |
| `chol_per_age` | `chol / age` | Normalises cholesterol for age. |
| `bp_chol_risk` | 1 if BP ≥ 140 **and** chol ≥ 240 | Combined ATP-III "high" thresholds, giving a non-linear interaction to linear models. |
| `st_exang` | `oldpeak × exang` | ST depression that happens together with exercise angina. |

After that, a `ColumnTransformer` applies **median imputation and StandardScaler** to the 10 numeric features, and **most-frequent imputation and OneHotEncoder(handle_unknown="ignore")** to the 7 categorical ones. The result is 29 model inputs.

## 5.2 Models and tuning

There is a stratified 80/20 hold-out split (seed 2003). On the 80 % part, `GridSearchCV` runs **stratified 5-fold CV** over three model families, scoring accuracy, precision, recall, F1 and ROC-AUC, with `refit="roc_auc"`. I chose ROC-AUC because the API returns a probability and the decision threshold is a clinical choice. A threshold-free ranking metric is the fair way to compare models.

| Family | Grid | Candidates |
|---|---|---|
| Logistic Regression | C ∈ {0.01 … 5}, penalty ∈ {L1, L2}, class_weight ∈ {None, balanced} | 24 |
| Random Forest | n_estimators ∈ {200, 400}, max_depth ∈ {3, 5, 8, None}, min_samples_leaf ∈ {1, 3, 5}, max_features ∈ {sqrt, 0.5} | 48 |
| Gradient Boosting | n_estimators ∈ {100, 200}, learning_rate ∈ {0.03, 0.1}, max_depth ∈ {2, 3}, subsample ∈ {0.8, 1.0} | 16 |

## 5.3 Results

| Model (best params) | CV acc | CV prec | CV rec | **CV ROC-AUC** | Test ROC-AUC | Test acc |
|---|---|---|---|---|---|---|
| **LogReg** (C = 0.1, L2, balanced) | 0.847 | 0.844 | 0.820 | **0.923** | **0.882** | 0.787 |
| Random Forest (400, depth 5, leaf 5, sqrt) | – | – | – | 0.919 | 0.873 | 0.787 |
| Gradient Boosting (200, lr 0.03, depth 3, sub 0.8) | – | – | – | 0.916 | 0.848 | 0.820 |

![Model comparison](../reports/figures/model_comparison.png){width=80%}

![Logistic Regression hold-out diagnostics: ROC, PR, confusion matrix](../reports/figures/diagnostics_logreg.png){width=100%}

**Selection.** All three families perform within 0.01 CV ROC-AUC of each other, which is expected for 303 rows. I chose the **regularised Logistic Regression** for four reasons:
(i) it has the best CV and hold-out ROC-AUC;
(ii) the strongest regularisation (C = 0.1) won, which suggests the tree models were fitting noise;
(iii) its coefficients are directly interpretable, which matters for a clinical audience (largest standardised coefficients: `ca` +0.75, `cp = 4` +0.61, `thal = 7` +0.48 against `thal = 3` −0.47, male sex, and the engineered `st_exang` +0.38);
(iv) it is small and fast, at about 5 to 10 ms per request end to end, including HTTP.
Gradient Boosting has the highest hold-out *accuracy* at the 0.5 threshold, but on 61 test rows that is a 2-patient difference, which is not significant. The final model is refit on all 303 rows before packaging.

# 6. Experiment tracking (MLflow)

`heartml.train` logs to MLflow with a SQLite backend (`mlflow.db`), so the model registry is available:

* **Parent run per model family:** best hyper-parameters, CV mean of all 5 metrics, hold-out metrics, fit time, tags (family, dataset, author), plus these artifacts: ROC/PR/confusion-matrix plot, feature-importance plot, full `cv_results_` CSV, and the fitted pipeline as an **MLflow model with an inferred signature and an input example**.
* **Nested child run per grid candidate** with its parameters and the CV mean ± std of each metric. That is 88 child runs per training.
* The winner is **registered** as `heart-disease-classifier` (versioned).

![MLflow experiment: parent runs with nested candidates](../screenshots/03_mlflow_experiment_runs.png){width=100%}

![Best run artifacts: MLflow model, signature, plots, CV results](../screenshots/05_mlflow_run_artifacts.png){width=100%}

![Comparing the three model families in MLflow](../screenshots/07_mlflow_compare_models.png){width=100%}

In CI, `mlflow.db` and `mlruns/` are uploaded as the `mlflow-tracking` workflow artifact, so every pipeline run's experiments can be downloaded and opened with `mlflow ui`.

# 7. Packaging and reproducibility

* **Model format:** `models/heart_model.joblib` (the full sklearn pipeline) plus `models/model_meta.json` (family, params, CV and test metrics, threshold, input schema, sklearn and Python versions, training time, MLflow run id). The same model is also stored in MLflow format in the run artifacts.
* **Environment:** `requirements.txt` pins every direct dependency, including SQLAlchemy and Alembic, after an unpinned SQLAlchemy 2.1 broke MLflow during development. A slim `requirements-serve.txt` reuses the *same* numpy, pandas and scikit-learn pins, so the pickled pipeline loads in the container with identical library versions. Python 3.11 is used locally, in CI and in the image.
* **Determinism:** one global seed (2003) controls the split, the CV shuffling and the tree models. Re-running training gives identical metrics.
* **Installable package:** `pyproject.toml` (`heartml`) plus a `Makefile` with `setup / data / eda / train / test / serve / docker-build / kind-deploy` targets.

# 8. CI/CD pipeline and automated testing

**Tests (29, pytest):** `tests/test_data.py` covers target binarisation, duplicate removal, range clipping, immutability of the input and the missing-file error. `test_features.py` checks the engineered feature values, NaN propagation, the absence of NaN after preprocessing, the scaling, unseen categories and feature names. `test_model.py` covers metrics, the probability contract, missing optional inputs and joblib round-trip equality. `test_api.py` covers health and readiness, prediction, 422 validation errors, batch, Prometheus exposition, and 503 when no model is loaded. `test_train.py` runs an end-to-end training run on synthetic data inside a temporary sandbox.

![pytest: 29 tests passing, with coverage](../screenshots/01_pytest_unit_tests.png){width=70%}

**GitHub Actions (`.github/workflows/ci.yml`)** runs on push, pull request and manual dispatch:

| Job | What it does | Fails when | Artifacts |
|---|---|---|---|
| 1 Lint | `ruff check` (GitHub annotations) and `ruff format --check` | style or lint error | – |
| 2 Test | `pytest -v` with coverage | any test fails (exit code propagated through `tee`) | junit.xml, coverage.xml, pytest.log |
| 3 Train | download data, EDA, full training with MLflow, **quality gate** CV ROC-AUC ≥ 0.85, model table in the job summary | gate or training error | model, mlflow-tracking, figures |
| 4 Docker | Buildx build (GHA cache), run the container, `/ready`, assert the `/predict` contract, assert that invalid input returns 422, push to GHCR on `main` | build or smoke failure | smoke.json, container.log |
| 5 K8s validate | `helm lint`, `helm template`, `kubeconform -strict` on all manifests | invalid manifest | – |

![GitHub Actions run: all jobs green](../screenshots/08_github_actions_run.png){width=100%}

# 9. Containerisation and production deployment

**Docker.** A multi-stage build: the builder stage compiles wheels, and the runtime stage is `python:3.11-slim`. It installs those wheels through a bind mount (so they do not stay in a layer), runs as a non-root UID 10001, has a `HEALTHCHECK` on `/health`, and uses a single uvicorn worker per container so Prometheus counters stay consistent. Kubernetes handles scaling instead.

![Docker build, run and /predict from the container](../screenshots/09_docker_build_run.png){width=100%}

**API contract.** `POST /predict` takes one JSON patient record, validated by Pydantic with clinical ranges (for example age 18 to 100). `ca` and `thal` are nullable. The response is `{prediction, label, probability_disease, confidence, risk_band}`, where confidence is the probability of the predicted class.

**Kubernetes.** The cluster is a local **kind** cluster (Kubernetes v1.36) with **ingress-nginx** and metrics-server. The app is deployed with the **Helm chart** `helm/heart-disease-api`, which contains a ConfigMap, a Deployment (2 replicas, RollingUpdate with maxUnavailable 0, readiness probe on `/ready`, liveness probe on `/health`, resource requests and limits, read-only root FS, all capabilities dropped, Prometheus scrape annotations), a ClusterIP Service, an **Ingress**, an HPA (2 to 5 pods at 70 % CPU) and an optional LoadBalancer Service for cloud clusters. Equivalent plain manifests are in `k8s/app/`. Everything is automated by `scripts/deploy_kind.sh`, which uses an isolated kubeconfig.

![Cluster state: Helm release, 2/2 pods, Service, Ingress, HPA, monitoring](../screenshots/10_k8s_deployment_status.png){width=100%}

![Endpoint verification through the Ingress](../screenshots/11_k8s_ingress_predict_curl.png){width=80%}

![Swagger UI served through the Ingress](../screenshots/12_fastapi_swagger_docs.png){width=85%}

**Access instructions (local testing):** `./scripts/deploy_kind.sh`, then `curl -X POST localhost:8088/predict -H 'content-type: application/json' -d @sample_input.json`. The same chart deploys to EKS, GKE or AKS with `--set image.repository=ghcr.io/shivam2003-dev/heart-disease-api --set loadBalancer.enabled=true`.

**GitOps with Argo CD.** After the first Helm install, ownership of the release moves to **Argo CD**, which runs in the same kind cluster. Two `Application` objects (`argocd/`) track this GitHub repository: `heart-api` renders the Helm chart from `helm/heart-disease-api` on `main`, and `heart-monitoring` applies `k8s/monitoring`. Automated sync is enabled with `prune` (resources deleted from git are deleted from the cluster) and `selfHeal` (manual `kubectl` drift is reverted). This closes the CD loop: CI builds and pushes the image, and a commit to the chart is the deployment. To test self-heal, I made two manual changes outside git: I set `LOG_LEVEL=DEBUG` in the ConfigMap and deleted the `heart-api` Service. Argo CD detected the drift, recreated the Service and reset the ConfigMap to the value in git without any manual step.

![Argo CD: both applications Synced and Healthy](../screenshots/17_argocd_applications.png){width=100%}

![Argo CD resource tree for heart-api (Helm chart from GitHub)](../screenshots/18_argocd_heart_api_tree.png){width=100%}

![Self-heal test: manual drift reverted to the git state](../screenshots/19_argocd_selfheal.png){width=85%}

# 10. Monitoring and logging

* **Logging:** an HTTP middleware writes one structured **JSON log line per request** (request id, method, path, status, latency in ms, client) and one per prediction (label and probability). It also returns the `x-request-id` header for tracing. Logs go to stdout, where `kubectl logs` and any cluster log shipper can collect them.
* **Metrics:** `/metrics` exposes `api_requests_total{method,path,status}`, the `api_request_latency_seconds` histogram, `model_predictions_total{label}`, the `model_disease_probability` histogram and the `model_loaded` gauge.
* **Prometheus** runs in the cluster and uses Kubernetes **pod service discovery** with the scrape annotations, so each replica is scraped separately and counters are not mixed up behind the Service.
* **Grafana** is provisioned automatically with the datasource and the dashboard *Heart Disease API: Live Monitoring*. It shows total predictions, req/s, p95 latency, error rate, traffic by path and status, p50/p95/p99 latency, predictions by label, and the **mean predicted P(disease)**, a simple prediction-drift signal: a sustained shift means the incoming patient population has changed.

![Structured JSON request logs from a pod](../screenshots/13_api_request_logs.png){width=100%}

![Prometheus discovering and scraping both API pods](../screenshots/14_prometheus_targets.png){width=90%}

![Grafana dashboard under synthetic load (5 % deliberately invalid requests)](../screenshots/16_grafana_dashboard.png){width=100%}

# 11. Architecture and limitations

![End-to-end architecture](../reports/figures/architecture.png){width=100%}

**Limitations.** 303 patients from a single hospital (Cleveland, 1988) is a small dataset, and the hold-out metrics have wide confidence intervals (± about 0.08 ROC-AUC). The model is a risk-ranking aid, not a diagnostic device. The 0.5 threshold is a default; a screening deployment would lower it to favour recall.

**Possible future enhancements (beyond the assignment scope).** All nine assignment tasks are implemented and verified above. If this system went to real production, natural extensions would be: training on all four UCI sites, probability calibration, Prometheus alert rules on the drift panel, automated MLflow registry promotion from CI, and blue/green or canary rollouts (Argo Rollouts) on top of the Argo CD GitOps setup.

**Deliverables index.** Code in `src/` and `api/`; Dockerfile and docker-compose; `requirements*.txt`; data and the download script in `data/`; notebooks in `notebooks/`; `tests/`; `.github/workflows/ci.yml`; `k8s/`, `helm/` and `argocd/`; `screenshots/`; this report in `docs/`; and the pipeline video walkthrough at <https://youtu.be/TpHhHh6XtAA>.
