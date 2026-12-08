# syntax=docker/dockerfile:1.7
# ---------- stage 1: build wheels for runtime deps ----------
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements-serve.txt

# ---------- stage 2: slim runtime ----------
FROM python:3.11-slim
LABEL org.opencontainers.image.title="heart-disease-api" \
      org.opencontainers.image.source="https://github.com/shivam2003-dev/heart-disease-mlops" \
      org.opencontainers.image.authors="shivam2003-dev"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    MODEL_PATH=/app/models/heart_model.joblib \
    PORT=8000 WORKERS=1
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels /wheels/*
COPY src/ src/
COPY api/ api/
COPY models/heart_model.joblib models/model_meta.json models/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS} --no-access-log"]
