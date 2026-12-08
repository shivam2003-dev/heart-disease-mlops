"""Train, tune, compare and package heart-disease classifiers with MLflow tracking.

    python -m heartml.train                      # full grid, logs to ./mlruns.db
    python -m heartml.train --quick              # small grid (CI)

Every grid candidate becomes a nested MLflow child run (params + mean CV metrics);
each model family gets a parent run with hold-out metrics, plots and the fitted
pipeline. The best family (by CV ROC-AUC) is saved to models/ and registered.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import UTC, datetime

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from heartml import __version__
from heartml.config import (
    FIG_DIR,
    INPUT_FEATURES,
    MODEL_DIR,
    MODEL_META,
    MODEL_PATH,
    ROOT,
    SEED,
    TARGET,
)
from heartml.data import clean, load_raw, save_clean
from heartml.evaluate import classification_metrics, plot_diagnostics
from heartml.features import build_pipeline

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
EXPERIMENT = "heart-disease-uci"
REGISTERED_NAME = "heart-disease-classifier"


def search_spaces(quick: bool) -> dict:
    if quick:
        return {
            "logreg": (
                LogisticRegression(max_iter=2000, solver="liblinear"),
                {"model__C": [0.1, 1.0]},
            ),
            "random_forest": (
                RandomForestClassifier(random_state=SEED, n_jobs=-1),
                {"model__n_estimators": [100], "model__max_depth": [4, None]},
            ),
        }
    return {
        "logreg": (
            LogisticRegression(max_iter=5000, solver="liblinear"),
            {
                "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                "model__penalty": ["l1", "l2"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 3, 5],
                "model__max_features": ["sqrt", 0.5],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }


def _log_children(gs: GridSearchCV, family: str) -> None:
    res = gs.cv_results_
    for i, params in enumerate(res["params"]):
        with mlflow.start_run(run_name=f"{family}-cand-{i:02d}", nested=True):
            mlflow.set_tag("family", family)
            mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
            for s in SCORING:
                mlflow.log_metric(f"cv_{s}_mean", float(res[f"mean_test_{s}"][i]))
                mlflow.log_metric(f"cv_{s}_std", float(res[f"std_test_{s}"][i]))


def run(quick: bool = False, tracking_uri: str | None = None) -> dict:
    tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    df = clean(load_raw())
    save_clean(df)
    X, y = df[INPUT_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    summary: dict = {}

    for family, (est, grid) in search_spaces(quick).items():
        t0 = time.time()
        with mlflow.start_run(run_name=family) as parent:
            mlflow.set_tags(
                {
                    "family": family,
                    "quick": str(quick),
                    "dataset": "uci-cleveland-303",
                    "author": "shivam2003-dev",
                }
            )
            gs = GridSearchCV(
                build_pipeline(est), grid, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=-1
            )
            gs.fit(X_tr, y_tr)
            _log_children(gs, family)

            best = gs.best_estimator_
            proba = best.predict_proba(X_te)[:, 1]
            pred = (proba >= 0.5).astype(int)
            test_m = classification_metrics(y_te, pred, proba)
            i = gs.best_index_
            cv_m = {s: float(gs.cv_results_[f"mean_test_{s}"][i]) for s in SCORING}

            mlflow.log_params({k.replace("model__", ""): v for k, v in gs.best_params_.items()})
            mlflow.log_params(
                {
                    "cv_folds": 5,
                    "test_size": 0.2,
                    "seed": SEED,
                    "n_candidates": len(gs.cv_results_["params"]),
                }
            )
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_m.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
            mlflow.log_metric("fit_seconds", time.time() - t0)
            for p in plot_diagnostics(best, X_te, y_te, FIG_DIR, family):
                mlflow.log_artifact(str(p), artifact_path="plots")
            pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(
                FIG_DIR / f"cv_results_{family}.csv", index=False
            )
            mlflow.log_artifact(str(FIG_DIR / f"cv_results_{family}.csv"), "cv")
            mlflow.sklearn.log_model(
                best,
                artifact_path="model",
                signature=infer_signature(X_te, proba),
                input_example=X_te.head(3),
            )
            summary[family] = {
                "run_id": parent.info.run_id,
                "cv": cv_m,
                "test": test_m,
                "best_params": gs.best_params_,
                "model": best,
            }
            print(
                f"[train] {family:18s} cv_auc={cv_m['roc_auc']:.3f} "
                f"test_auc={test_m['roc_auc']:.3f} test_acc={test_m['accuracy']:.3f}"
            )

    winner = max(summary, key=lambda k: summary[k]["cv"]["roc_auc"])
    w = summary[winner]
    # refit winner on ALL data for the production artifact
    final = w["model"].fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    meta = {
        "model_family": winner,
        "model_version": __version__,
        "mlflow_run_id": w["run_id"],
        "best_params": {k.replace("model__", ""): v for k, v in w["best_params"].items()},
        "cv_metrics": w["cv"],
        "test_metrics": w["test"],
        "comparison": {
            k: {
                "cv_roc_auc": v["cv"]["roc_auc"],
                "test_roc_auc": v["test"]["roc_auc"],
                "test_accuracy": v["test"]["accuracy"],
            }
            for k, v in summary.items()
        },
        "input_features": INPUT_FEATURES,
        "threshold": 0.5,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "n_train_rows": int(len(X)),
    }
    MODEL_META.write_text(json.dumps(meta, indent=2, default=str))
    try:
        mlflow.register_model(f"runs:/{w['run_id']}/model", REGISTERED_NAME)
    except Exception as exc:  # file-store backends do not support the registry
        print(f"[train] registry skipped: {exc}")
    print(f"[train] winner={winner} -> {MODEL_PATH}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small grid for CI")
    p.add_argument("--tracking-uri", default=None)
    a = p.parse_args()
    run(quick=a.quick, tracking_uri=a.tracking_uri)


if __name__ == "__main__":
    main()
