import joblib
import numpy as np

from heartml.evaluate import classification_metrics, feature_importance
from heartml.predict import predict_records, risk_band


def test_metrics_perfect():
    m = classification_metrics([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "roc_auc": 1.0}


def test_predict_proba_shape(fitted_model, raw_df):
    from heartml.config import INPUT_FEATURES
    from heartml.data import clean

    p = fitted_model.predict_proba(clean(raw_df)[INPUT_FEATURES])
    assert p.shape[1] == 2 and np.allclose(p.sum(axis=1), 1)


def test_predict_records_contract(fitted_model, sample_record):
    out = predict_records([sample_record], model=fitted_model)[0]
    assert out["prediction"] in (0, 1)
    assert 0.5 <= out["confidence"] <= 1.0
    assert 0.0 <= out["probability_disease"] <= 1.0
    assert out["risk_band"] in {"low", "moderate", "high"}


def test_predict_with_missing_optional(fitted_model, sample_record):
    rec = dict(sample_record, ca=None, thal=None)
    assert predict_records([rec], model=fitted_model)[0]["prediction"] in (0, 1)


def test_risk_band_edges():
    assert risk_band(0.1) == "low" and risk_band(0.45) == "moderate" and risk_band(0.9) == "high"


def test_model_roundtrip(tmp_path, fitted_model, sample_record):
    p = tmp_path / "m.joblib"
    joblib.dump(fitted_model, p)
    a = predict_records([sample_record], model=fitted_model)
    b = predict_records([sample_record], model=joblib.load(p))
    assert a == b


def test_feature_importance_logreg(fitted_model):
    names, vals = feature_importance(fitted_model)
    assert len(names) == len(vals) > 0
