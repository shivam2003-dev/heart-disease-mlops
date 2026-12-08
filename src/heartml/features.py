"""Feature engineering + preprocessing, all inside one sklearn Pipeline.

Keeping every transform in the pipeline means the exact same code path runs in
training, cross-validation, and the FastAPI container -> full reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heartml.config import CATEGORICAL_RAW, ENGINEERED, NUMERIC_RAW


class ClinicalFeatures(BaseEstimator, TransformerMixin):
    """Adds clinically-motivated derived features.

    hr_reserve_pct : achieved max heart rate as % of age-predicted max (220-age).
                     Low chronotropic response is a known ischaemia marker.
    chol_per_age   : cholesterol normalised by age.
    bp_chol_risk   : 1 if resting BP >= 140 AND chol >= 240 (both ATP-III "high").
    st_exang       : interaction of ST depression with exercise-induced angina.
    """

    def fit(self, X, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        age = X["age"].astype(float)
        X["hr_reserve_pct"] = X["thalach"] / (220.0 - age) * 100.0
        X["chol_per_age"] = X["chol"] / age
        X["bp_chol_risk"] = ((X["trestbps"] >= 140) & (X["chol"] >= 240)).astype(float)
        X.loc[X["trestbps"].isna() | X["chol"].isna(), "bp_chol_risk"] = np.nan
        X["st_exang"] = X["oldpeak"] * X["exang"]
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(base + ENGINEERED, dtype=object)


def build_preprocessor() -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    cols = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_RAW + ENGINEERED),
            ("cat", categorical, CATEGORICAL_RAW),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("clinical", ClinicalFeatures()), ("columns", cols)])


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])
