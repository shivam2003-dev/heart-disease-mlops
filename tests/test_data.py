import numpy as np
import pandas as pd
import pytest

from heartml.config import TARGET
from heartml.data import clean, load_raw, missing_report, save_clean, split_xy


def test_target_is_binary(raw_df):
    df = clean(raw_df)
    assert TARGET in df and "num" not in df
    assert set(df[TARGET].unique()) <= {0, 1}
    assert (df[TARGET] == (raw_df.drop_duplicates()["num"].values > 0)).all()


def test_duplicates_removed(raw_df):
    assert len(clean(raw_df)) == len(raw_df) - 1


def test_impossible_values_become_nan(raw_df):
    df = clean(raw_df)
    assert np.isnan(df.loc[7, "chol"])
    assert df["chol"].dropna().between(80, 700).all()


def test_missing_report(raw_df):
    rep = missing_report(clean(raw_df))
    assert {"ca", "thal", "chol"} <= set(rep.index)


def test_clean_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(before, raw_df)


def test_split_xy(raw_df):
    X, y = split_xy(clean(raw_df))
    assert TARGET not in X and len(X) == len(y)


def test_save_and_reload(tmp_path, raw_df):
    p = save_clean(clean(raw_df), tmp_path / "x" / "clean.csv")
    assert p.exists() and len(pd.read_csv(p)) == len(raw_df) - 1


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_raw(tmp_path / "nope.csv")
