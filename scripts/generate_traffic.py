"""Fire randomised /predict requests at the API so dashboards have data.

python scripts/generate_traffic.py --url http://localhost:8088 --n 300
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request


def record(rng: random.Random) -> dict:
    sick = rng.random() < 0.45
    return {
        "age": rng.randint(35, 75),
        "sex": rng.choice([0, 1, 1]),
        "cp": rng.choice([4, 4, 3] if sick else [1, 2, 3]),
        "trestbps": rng.randint(105, 175),
        "chol": rng.randint(170, 340),
        "fbs": rng.choice([0, 0, 1]),
        "restecg": rng.choice([0, 2]),
        "thalach": rng.randint(100, 150) if sick else rng.randint(140, 190),
        "exang": int(sick and rng.random() < 0.6),
        "oldpeak": round(rng.uniform(0.8, 3.5) if sick else rng.uniform(0, 1.2), 1),
        "slope": rng.choice([2, 3] if sick else [1, 1, 2]),
        "ca": rng.choice([1, 2, 3] if sick else [0, 0, 1]),
        "thal": rng.choice([7, 6] if sick else [3, 3, 7]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--delay", type=float, default=0.05)
    p.add_argument("--bad-ratio", type=float, default=0.05, help="share of invalid payloads")
    a = p.parse_args()
    rng = random.Random(2003)
    ok = err = 0
    for _ in range(a.n):
        body = record(rng)
        if rng.random() < a.bad_ratio:
            body["age"] = 999
        req = urllib.request.Request(
            f"{a.url}/predict",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=5).read()
            ok += 1
        except urllib.error.HTTPError:
            err += 1
        time.sleep(a.delay)
    print(f"sent={a.n} ok={ok} rejected={err}")


if __name__ == "__main__":
    main()
