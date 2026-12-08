"""Loading and cleaning of the raw UCI file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from heartml.config import CATEGORICAL_RAW, DATA_CLEAN, DATA_RAW, NUMERIC_RAW, TARGET

VALID_RANGES = {
    "age": (18, 100),
    "trestbps": (60, 250),
    "chol": (80, 700),
    "thalach": (50, 230),
    "oldpeak": (0, 10),
}


def load_raw(path: Path = DATA_RAW) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing – run `python data/download_data.py` first")
    return pd.read_csv(path, na_values="?")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy.

    * `num` (0-4 severity) -> binary `target` (1 = disease present)
    * drop exact duplicates
    * clip physiologically impossible values to NaN (imputed later in the pipeline)
    * cast categorical codes to int where present (keeps NaN as float)
    Missing `ca`/`thal` are *not* imputed here: imputation lives in the model
    pipeline so it is learned on train folds only (no leakage) and reused at serving.
    """
    out = df.copy()
    if "num" in out.columns:
        out[TARGET] = (out["num"] > 0).astype(int)
        out = out.drop(columns=["num"])
    out = out.drop_duplicates().reset_index(drop=True)
    for col, (lo, hi) in VALID_RANGES.items():
        if col in out:
            bad = ~out[col].between(lo, hi) & out[col].notna()
            out.loc[bad, col] = float("nan")
    for col in NUMERIC_RAW + CATEGORICAL_RAW:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def missing_report(df: pd.DataFrame) -> pd.Series:
    m = df.isna().sum()
    return m[m > 0]


def save_clean(df: pd.DataFrame, path: Path = DATA_CLEAN) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def split_xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET]


if __name__ == "__main__":
    d = clean(load_raw())
    print("missing:\n", missing_report(d))
    print("saved ->", save_clean(d))
