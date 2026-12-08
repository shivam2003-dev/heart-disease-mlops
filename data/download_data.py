"""Download the UCI Heart Disease (Cleveland) dataset.

Usage:
    python data/download_data.py            # writes data/raw/heart_cleveland.csv

Source: https://archive.ics.uci.edu/dataset/45/heart+disease
The processed Cleveland file has 303 rows, 13 features + 1 target ("num", 0-4).
Missing values are encoded as "?" (columns `ca` and `thal`).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "raw" / "heart_cleveland.csv"


def download(url: str = UCI_URL, out: Path = DEFAULT_OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] fetching {url}")
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (trusted UCI URL)
        raw = resp.read()
    sha = hashlib.sha256(raw).hexdigest()
    tmp = out.with_suffix(".data")
    tmp.write_bytes(raw)
    df = pd.read_csv(tmp, header=None, names=COLUMNS, na_values="?")
    df.to_csv(out, index=False)
    tmp.unlink()
    print(f"[download] rows={len(df)} cols={df.shape[1]} sha256={sha[:16]}… -> {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=UCI_URL)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    download(a.url, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
