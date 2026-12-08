"""Thin inference wrapper shared by the API and the CLI."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from heartml.config import INPUT_FEATURES, MODEL_META, MODEL_PATH


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH)):
    return joblib.load(path)


def load_meta(path: Path = MODEL_META) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def risk_band(p: float) -> str:
    return "low" if p < 0.3 else ("moderate" if p < 0.6 else "high")


def predict_records(records: list[dict], model=None, threshold: float = 0.5) -> list[dict]:
    model = model or load_model()
    X = pd.DataFrame(records)[INPUT_FEATURES]
    proba = model.predict_proba(X)[:, 1]
    out = []
    for p in proba:
        label = int(p >= threshold)
        out.append(
            {
                "prediction": label,
                "label": "heart_disease" if label else "no_heart_disease",
                "probability_disease": round(float(p), 4),
                "confidence": round(float(p if label else 1 - p), 4),
                "risk_band": risk_band(float(p)),
            }
        )
    return out


if __name__ == "__main__":
    payload = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else json.load(sys.stdin)
    recs = payload if isinstance(payload, list) else [payload]
    print(json.dumps(predict_records(recs), indent=2))
