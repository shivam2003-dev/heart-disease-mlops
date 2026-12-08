"""Central configuration: paths, column groups, random seed."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "heart_cleveland.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "heart_clean.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "heart_model.joblib"
MODEL_META = MODEL_DIR / "model_meta.json"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 2003
TARGET = "target"

# Raw clinical inputs the API accepts (UCI names)
NUMERIC_RAW = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_RAW = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
INPUT_FEATURES = NUMERIC_RAW + CATEGORICAL_RAW

# Engineered (derived inside the sklearn pipeline, so serving needs raw inputs only)
ENGINEERED = ["hr_reserve_pct", "chol_per_age", "bp_chol_risk", "st_exang"]
