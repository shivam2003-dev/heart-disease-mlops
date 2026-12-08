"""FastAPI serving layer for the heart-disease classifier.

Endpoints
  GET  /health        liveness
  GET  /ready         readiness (model loaded)
  GET  /model-info    metadata of the packaged model
  POST /predict       single record  -> prediction + confidence
  POST /predict/batch many records
  GET  /metrics       Prometheus exposition
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from api.schemas import BatchRequest, BatchResponse, PatientRecord, Prediction
from heartml.config import MODEL_META, MODEL_PATH
from heartml.predict import load_meta, load_model, predict_records

SERVICE = "heart-disease-api"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        base.update(getattr(record, "extra_fields", {}))
        return json.dumps(base)


def _setup_logging() -> logging.Logger:
    log = logging.getLogger(SERVICE)
    log.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log_file = os.getenv("LOG_FILE")
        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(JsonFormatter())
            log.addHandler(fh)
    log.propagate = False
    return log


logger = _setup_logging()

REQUESTS = Counter("api_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram(
    "api_request_latency_seconds",
    "Request latency",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("model_predictions_total", "Predictions served", ["label"])
PROBA = Histogram(
    "model_disease_probability", "Predicted P(disease)", buckets=[i / 10 for i in range(1, 11)]
)
MODEL_LOADED = Gauge("model_loaded", "1 if model is loaded")

STATE: dict = {"model": None, "meta": {}}


def _load() -> None:
    path = os.getenv("MODEL_PATH", str(MODEL_PATH))
    try:
        STATE["model"] = load_model(path)
        STATE["meta"] = load_meta(MODEL_META)
        MODEL_LOADED.set(1)
        logger.info(
            "model loaded",
            extra={"extra_fields": {"path": path, "family": STATE["meta"].get("model_family")}},
        )
    except Exception as exc:  # keep process alive; /ready reports failure
        MODEL_LOADED.set(0)
        logger.error("model load failed", extra={"extra_fields": {"error": str(exc)}})


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load()
    yield


app = FastAPI(
    title="Heart Disease Risk API",
    version="1.0.0",
    lifespan=lifespan,
    description="UCI Heart Disease classifier – MLOps assignment (shivam2003-dev)",
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        dur = time.perf_counter() - start
        path = request.url.path
        if path != "/metrics":
            REQUESTS.labels(request.method, path, str(status)).inc()
            LATENCY.labels(path).observe(dur)
            logger.info(
                "request",
                extra={
                    "extra_fields": {
                        "request_id": rid,
                        "method": request.method,
                        "path": path,
                        "status": status,
                        "latency_ms": round(dur * 1000, 2),
                        "client": request.client.host if request.client else None,
                    }
                },
            )


def _model():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return STATE["model"]


def _serve(records: list[PatientRecord]) -> list[dict]:
    threshold = float(STATE["meta"].get("threshold", 0.5))
    preds = predict_records([r.model_dump() for r in records], model=_model(), threshold=threshold)
    for p in preds:
        PREDICTIONS.labels(p["label"]).inc()
        PROBA.observe(p["probability_disease"])
    return preds


@app.get("/")
def root():
    return {"service": SERVICE, "docs": "/docs", "predict": "POST /predict"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model_family": STATE["meta"].get("model_family")}


@app.get("/model-info")
def model_info():
    meta = dict(STATE["meta"])
    meta.pop("comparison", None)
    return meta


@app.post("/predict", response_model=Prediction)
def predict(record: PatientRecord):
    pred = _serve([record])[0]
    logger.info(
        "prediction",
        extra={"extra_fields": {"label": pred["label"], "p": pred["probability_disease"]}},
    )
    return pred


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return {
        "model_version": STATE["meta"].get("model_version", "unknown"),
        "predictions": _serve(req.records),
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
