"""Metrics and diagnostic plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_proba) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def plot_diagnostics(model, X_test, y_test, out_dir: Path, tag: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title(f"ROC – {tag}")
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=axes[1])
    axes[1].set_title(f"Precision-Recall – {tag}")
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        ax=axes[2],
        cmap="Reds",
        display_labels=["No disease", "Disease"],
    )
    axes[2].set_title(f"Confusion matrix – {tag}")
    fig.tight_layout()
    p = out_dir / f"diagnostics_{tag}.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    imp = feature_importance(model)
    if imp is not None:
        names, vals = imp
        order = np.argsort(np.abs(vals))[-15:]
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.barh(np.array(names)[order], np.array(vals)[order], color="#b23a48")
        ax.set_title(f"Top features – {tag}")
        fig.tight_layout()
        p = out_dir / f"importance_{tag}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def feature_importance(model):
    prep, est = model.named_steps["prep"], model.named_steps["model"]
    try:
        names = prep.named_steps["columns"].get_feature_names_out()
    except Exception:  # pragma: no cover
        return None
    if hasattr(est, "feature_importances_"):
        return list(names), est.feature_importances_
    if hasattr(est, "coef_"):
        return list(names), est.coef_.ravel()
    return None
