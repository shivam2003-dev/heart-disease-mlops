"""Exploratory data analysis – writes publication-style figures to reports/figures.

python -m heartml.eda
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from heartml.config import CATEGORICAL_RAW, FIG_DIR, NUMERIC_RAW, TARGET  # noqa: E402
from heartml.data import clean, load_raw, missing_report  # noqa: E402

PALETTE = {0: "#3d7ea6", 1: "#c0392b"}
LABELS = {0: "No disease", 1: "Disease"}
CAT_NAMES = {
    "cp": {1: "typical", 2: "atypical", 3: "non-anginal", 4: "asymptomatic"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversible"},
    "slope": {1: "up", 2: "flat", 3: "down"},
    "sex": {0: "female", 1: "male"},
}


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def run() -> dict:
    sns.set_theme(style="whitegrid", context="notebook")
    raw = load_raw()
    df = clean(raw)
    out = {}

    # 1. class balance
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    raw["num"].value_counts().sort_index().plot.bar(ax=ax[0], color="#7f8c8d")
    ax[0].set_title("Original severity label `num` (0-4)")
    ax[0].set_xlabel("num")
    counts = df[TARGET].map(LABELS).value_counts()
    ax[1].bar(counts.index, counts.values, color=[PALETTE[0], PALETTE[1]])
    for i, v in enumerate(counts.values):
        ax[1].text(i, v + 2, f"{v} ({v / len(df):.0%})", ha="center")
    ax[1].set_title("Binary target after cleaning")
    out["class_balance"] = str(_save(fig, "eda_class_balance.png"))

    # 2. numeric histograms by class
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), NUMERIC_RAW, strict=True):
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET,
            kde=True,
            ax=ax,
            palette=PALETTE,
            stat="density",
            common_norm=False,
            bins=20,
        )
        ax.set_title(col)
    fig.suptitle("Numeric feature distributions by target", fontsize=14)
    fig.tight_layout()
    out["histograms"] = str(_save(fig, "eda_numeric_hist.png"))

    # 3. correlation heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    corr = df.corr(numeric_only=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.75},
    )
    ax.set_title("Pearson correlation (incl. target)")
    out["correlation"] = str(_save(fig, "eda_correlation.png"))

    # 4. categorical disease rate
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, col in zip(axes.ravel(), CATEGORICAL_RAW, strict=False):
        tmp = df[[col, TARGET]].dropna().copy()
        tmp[col] = tmp[col].astype(int).map(lambda v, c=col: CAT_NAMES.get(c, {}).get(v, v))
        rate = tmp.groupby(col)[TARGET].agg(["mean", "size"]).reset_index()
        ax.bar(rate[col].astype(str), rate["mean"], color="#c0392b", alpha=0.8)
        for i, (m, n) in enumerate(zip(rate["mean"], rate["size"], strict=True)):
            ax.text(i, m + 0.02, f"n={n}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Disease rate by {col}")
        ax.tick_params(axis="x", rotation=25)
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    out["categorical"] = str(_save(fig, "eda_categorical_rates.png"))

    # 5. boxplots for outliers
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, col in zip(axes, ["age", "trestbps", "chol", "thalach", "oldpeak"], strict=True):
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, ax=ax, palette=PALETTE, legend=False)
        ax.set_xticks([0, 1], ["No", "Yes"])
    fig.suptitle("Outlier view – boxplots by target")
    fig.tight_layout()
    out["boxplots"] = str(_save(fig, "eda_boxplots.png"))

    # 6. missing values
    miss = missing_report(raw)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(miss.index, miss.values, color="#e67e22")
    ax.set_title("Missing values in raw data ('?' markers)")
    out["missing"] = str(_save(fig, "eda_missing.png"))

    summary = {
        "rows_raw": int(len(raw)),
        "rows_clean": int(len(df)),
        "missing": {k: int(v) for k, v in miss.items()},
        "positive_rate": round(float(df[TARGET].mean()), 3),
        "top_corr_with_target": corr[TARGET]
        .drop(TARGET)
        .abs()
        .sort_values(ascending=False)
        .head(6)
        .round(3)
        .to_dict(),
        "figures": out,
    }
    (FIG_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "figures"}, indent=2))
    return summary


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    run()
