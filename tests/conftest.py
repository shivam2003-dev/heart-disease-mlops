import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from heartml.config import INPUT_FEATURES, TARGET
from heartml.features import build_pipeline


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Small synthetic frame in the raw UCI layout (incl. `num`, NaNs, a duplicate)."""
    rng = np.random.default_rng(7)
    n = 60
    df = pd.DataFrame(
        {
            "age": rng.integers(30, 77, n).astype(float),
            "sex": rng.integers(0, 2, n).astype(float),
            "cp": rng.integers(1, 5, n).astype(float),
            "trestbps": rng.integers(95, 190, n).astype(float),
            "chol": rng.integers(150, 400, n).astype(float),
            "fbs": rng.integers(0, 2, n).astype(float),
            "restecg": rng.integers(0, 3, n).astype(float),
            "thalach": rng.integers(90, 200, n).astype(float),
            "exang": rng.integers(0, 2, n).astype(float),
            "oldpeak": rng.uniform(0, 4, n).round(1),
            "slope": rng.integers(1, 4, n).astype(float),
            "ca": rng.integers(0, 4, n).astype(float),
            "thal": rng.choice([3.0, 6.0, 7.0], n),
            "num": rng.integers(0, 5, n),
        }
    )
    df.loc[3, "ca"] = np.nan
    df.loc[5, "thal"] = np.nan
    df.loc[7, "chol"] = 5000.0  # impossible value
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # duplicate row
    return df


@pytest.fixture
def fitted_model(raw_df):
    from heartml.data import clean

    df = clean(raw_df)
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(df[INPUT_FEATURES], df[TARGET])
    return pipe


@pytest.fixture
def sample_record() -> dict:
    return {
        "age": 63,
        "sex": 1,
        "cp": 4,
        "trestbps": 150,
        "chol": 280,
        "fbs": 0,
        "restecg": 2,
        "thalach": 118,
        "exang": 1,
        "oldpeak": 2.6,
        "slope": 2,
        "ca": 2,
        "thal": 7,
    }
