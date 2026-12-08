"""End-to-end smoke test of the training entry point on a synthetic dataset."""

import json

import joblib
import pytest

import heartml.train as train


@pytest.fixture
def sandbox(tmp_path, monkeypatch, raw_df):
    monkeypatch.setattr(train, "load_raw", lambda: raw_df)
    monkeypatch.setattr(train, "save_clean", lambda df: tmp_path / "clean.csv")
    monkeypatch.setattr(train, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "MODEL_PATH", tmp_path / "models" / "m.joblib")
    monkeypatch.setattr(train, "MODEL_META", tmp_path / "models" / "meta.json")
    monkeypatch.setattr(train, "FIG_DIR", tmp_path / "figs")
    return tmp_path


def test_quick_training_produces_artifacts(sandbox, sample_record):
    meta = train.run(quick=True, tracking_uri=f"file://{sandbox / 'mlruns'}")
    assert meta["model_family"] in {"logreg", "random_forest"}
    assert set(meta["comparison"]) == {"logreg", "random_forest"}
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= meta["cv_metrics"][k] <= 1.0
    saved = json.loads((sandbox / "models" / "meta.json").read_text())
    assert saved["input_features"] == meta["input_features"]
    model = joblib.load(sandbox / "models" / "m.joblib")
    import pandas as pd

    assert model.predict_proba(pd.DataFrame([sample_record]))[0].sum() == pytest.approx(1.0)
    assert any((sandbox / "figs").glob("diagnostics_*.png"))
    assert (sandbox / "mlruns").exists()
