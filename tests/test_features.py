import numpy as np
import pandas as pd

from heartml.config import ENGINEERED, INPUT_FEATURES
from heartml.data import clean
from heartml.features import ClinicalFeatures, build_preprocessor


def test_clinical_features_values():
    X = pd.DataFrame(
        [{"age": 60, "thalach": 128, "chol": 300, "trestbps": 150, "oldpeak": 2.0, "exang": 1}]
    )
    out = ClinicalFeatures().fit_transform(X)
    assert set(ENGINEERED) <= set(out.columns)
    assert out.loc[0, "hr_reserve_pct"] == 128 / 160 * 100
    assert out.loc[0, "chol_per_age"] == 5.0
    assert out.loc[0, "bp_chol_risk"] == 1.0
    assert out.loc[0, "st_exang"] == 2.0


def test_bp_chol_risk_nan_when_missing():
    X = pd.DataFrame(
        [{"age": 50, "thalach": 150, "chol": np.nan, "trestbps": 150, "oldpeak": 0.0, "exang": 0}]
    )
    assert np.isnan(ClinicalFeatures().transform(X).loc[0, "bp_chol_risk"])


def test_preprocessor_no_nans_and_scaled(raw_df):
    df = clean(raw_df)
    Xt = build_preprocessor().fit_transform(df[INPUT_FEATURES])
    assert not np.isnan(Xt).any()
    # first block = scaled numerics -> ~zero mean
    n_num = 6 + len(ENGINEERED)
    assert np.allclose(Xt[:, :n_num].mean(axis=0), 0, atol=1e-6)


def test_preprocessor_handles_unseen_category(raw_df):
    df = clean(raw_df)
    pre = build_preprocessor().fit(df[INPUT_FEATURES])
    row = df[INPUT_FEATURES].iloc[[0]].copy()
    row["thal"] = 99  # unseen
    assert pre.transform(row).shape[1] == pre.transform(df[INPUT_FEATURES].iloc[[0]]).shape[1]


def test_feature_names_out(raw_df):
    df = clean(raw_df)
    pre = build_preprocessor().fit(df[INPUT_FEATURES])
    names = pre.named_steps["columns"].get_feature_names_out()
    assert "hr_reserve_pct" in names and any(n.startswith("cp_") for n in names)
