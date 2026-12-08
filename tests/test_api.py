import pytest
from fastapi.testclient import TestClient

import api.main as main


@pytest.fixture
def client(fitted_model):
    with TestClient(main.app) as c:
        main.STATE["model"] = fitted_model
        main.STATE["meta"] = {"model_family": "test", "model_version": "t", "threshold": 0.5}
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client):
    assert client.get("/ready").status_code == 200


def test_predict_ok(client, sample_record):
    r = client.post("/predict", json=sample_record)
    assert r.status_code == 200
    body = r.json()
    assert {"prediction", "confidence", "probability_disease", "label"} <= body.keys()
    assert "x-request-id" in r.headers


def test_predict_validation_error(client, sample_record):
    bad = dict(sample_record, age=500)
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_missing_field(client, sample_record):
    bad = {k: v for k, v in sample_record.items() if k != "chol"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client, sample_record):
    r = client.post("/predict/batch", json={"records": [sample_record] * 3})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 3


def test_metrics_exposed(client, sample_record):
    client.post("/predict", json=sample_record)
    text = client.get("/metrics").text
    assert "api_requests_total" in text and "model_predictions_total" in text


def test_not_ready_returns_503(client, sample_record):
    main.STATE["model"] = None
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=sample_record).status_code == 503
