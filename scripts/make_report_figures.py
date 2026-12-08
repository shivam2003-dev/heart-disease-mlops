"""Draw the architecture diagram and the model-comparison chart used in the report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            fc=color,
            ec="#2d3436",
            lw=1.2,
            alpha=0.95,
        )
    )
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=8, color="#2d3436")


def arrow(ax, a, b, label="", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=14,
            lw=1.4,
            color="#2d3436",
            connectionstyle=f"arc3,rad={rad}",
        )
    )
    if label:
        ax.text(
            (a[0] + b[0]) / 2,
            (a[1] + b[1]) / 2 + 0.12,
            label,
            fontsize=7.5,
            ha="center",
            color="#636e72",
            style="italic",
        )


def architecture():
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    for x, y, w, h, t, c in [
        (0.2, 4.6, 6.4, 3.6, "Development & Training", "#f1f2f6"),
        (6.9, 4.6, 7.9, 3.6, "CI/CD – GitHub Actions", "#eef5ff"),
        (0.2, 0.2, 14.6, 4.1, "Serving – Kubernetes (kind) cluster", "#effaf3"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.2",
                fc=c,
                ec="#b2bec3",
                lw=1,
                ls="--",
            )
        )
        ax.text(x + 0.15, y + h - 0.28, t, fontsize=11, weight="bold", color="#2d3436")
    box(ax, 0.5, 6.3, 1.8, 1.1, "UCI repo", "download_data.py", "#ffeaa7")
    box(ax, 2.6, 6.3, 1.8, 1.1, "Clean + EDA", "heartml.data / eda", "#ffeaa7")
    box(ax, 4.7, 6.3, 1.7, 1.1, "Train + tune", "GridSearchCV ×3", "#fab1a0")
    box(ax, 4.7, 4.9, 1.7, 1.0, "MLflow", "runs · plots · registry", "#a29bfe")
    box(ax, 2.6, 4.9, 1.8, 1.0, "Model artifact", "joblib pipeline + meta", "#fab1a0")
    box(ax, 7.2, 6.4, 1.4, 1.0, "Lint", "ruff", "#81ecec")
    box(ax, 8.9, 6.4, 1.4, 1.0, "Test", "pytest + cov", "#81ecec")
    box(ax, 10.6, 6.4, 1.5, 1.0, "Train", "quality gate", "#81ecec")
    box(ax, 12.4, 6.4, 2.2, 1.0, "Docker build", "smoke test → GHCR", "#81ecec")
    box(ax, 9.6, 4.9, 2.9, 1.0, "Artifacts", "junit · coverage · model · mlflow", "#dfe6e9")
    box(ax, 12.8, 4.9, 1.8, 1.0, "K8s validate", "helm lint · kubeconform", "#81ecec")
    arrow(ax, (2.3, 6.85), (2.6, 6.85))
    arrow(ax, (4.4, 6.85), (4.7, 6.85))
    arrow(ax, (5.55, 6.3), (5.55, 5.9), "log")
    arrow(ax, (4.7, 6.5), (4.4, 5.6), "save")
    arrow(ax, (8.6, 6.9), (8.9, 6.9))
    arrow(ax, (10.3, 6.9), (10.6, 6.9))
    arrow(ax, (12.1, 6.9), (12.4, 6.9))
    arrow(ax, (11.3, 6.4), (11.1, 5.9))
    ax.text(6.75, 7.75, "git push", fontsize=8, ha="center", style="italic", color="#636e72")
    arrow(ax, (6.45, 7.5), (7.2, 7.1))
    # serving
    box(ax, 0.6, 2.2, 1.8, 1.1, "Client", "curl / Swagger / app", "#ffeaa7")
    box(ax, 2.9, 2.2, 2.0, 1.1, "Ingress-NGINX", "localhost:8088", "#55efc4")
    box(ax, 5.4, 2.2, 1.8, 1.1, "Service", "ClusterIP :80", "#55efc4")
    box(ax, 7.7, 2.9, 2.4, 1.0, "heart-api pod 1", "FastAPI · /predict · /metrics", "#74b9ff")
    box(ax, 7.7, 1.6, 2.4, 1.0, "heart-api pod 2", "FastAPI · /predict · /metrics", "#74b9ff")
    box(ax, 7.7, 0.45, 2.4, 0.9, "HPA", "2→5 replicas @70% CPU", "#dfe6e9")
    box(ax, 10.7, 2.2, 1.8, 1.1, "Prometheus", "pod SD scrape 5s", "#fdcb6e")
    box(ax, 12.9, 2.2, 1.7, 1.1, "Grafana", "live dashboard", "#fd79a8")
    box(
        ax,
        10.7,
        0.5,
        3.9,
        1.0,
        "JSON request logs",
        "request_id · path · status · latency",
        "#dfe6e9",
    )
    arrow(ax, (2.4, 2.75), (2.9, 2.75), "HTTP")
    arrow(ax, (4.9, 2.75), (5.4, 2.75))
    arrow(ax, (7.2, 2.85), (7.7, 3.3))
    arrow(ax, (7.2, 2.65), (7.7, 2.1))
    arrow(ax, (10.7, 2.95), (10.1, 3.35), "scrape")
    arrow(ax, (10.7, 2.5), (10.1, 2.1))
    arrow(ax, (12.5, 2.75), (12.9, 2.75), "PromQL")
    arrow(ax, (10.1, 1.9), (10.7, 1.2), "stdout")
    arrow(ax, (13.5, 6.4), (8.9, 3.9), rad=0.15)
    ax.text(10.3, 4.45, "image (kind load / GHCR)", fontsize=7.5, style="italic", color="#636e72")
    ax.set_title("Heart-Disease MLOps – system architecture", fontsize=15, weight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=140)
    plt.close(fig)


def comparison():
    m = json.loads((ROOT / "models" / "model_meta.json").read_text())
    names = list(m["comparison"])
    cv = [m["comparison"][n]["cv_roc_auc"] for n in names]
    te = [m["comparison"][n]["test_roc_auc"] for n in names]
    acc = [m["comparison"][n]["test_accuracy"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    import numpy as np

    x = np.arange(len(names))
    for i, (vals, lab, c) in enumerate(
        [
            (cv, "CV ROC-AUC (5-fold)", "#2e86de"),
            (te, "Hold-out ROC-AUC", "#c0392b"),
            (acc, "Hold-out accuracy", "#7f8c8d"),
        ]
    ):
        bars = ax.bar(x + (i - 1) * 0.26, vals, 0.26, label=lab, color=c)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0.7, 1.0)
    ax.set_title(f"Model comparison – winner: {m['model_family']} (selected on CV ROC-AUC)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    comparison()
    print("ok")
