FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

# LightGBM requires libgomp1 (OpenMP) on python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install minimal runtime dependencies (no training dataset or MLflow/AWS secrets in container)
RUN pip install --no-cache-dir \
    catboost==1.2.10 \
    lightgbm==4.7.0 \
    scikit-learn==1.9.1 \
    scipy==1.18.1 \
    joblib==1.6.0 \
    fastapi==0.165.2 \
    numpy==2.5.5 \
    pandas==3.1.2 \
    pydantic==2.14.4 \
    uvicorn==0.55.0

COPY src/__init__.py src/__init__.py
COPY src/config.py src/config.py
COPY src/data_validation.py src/data_validation.py
COPY src/features.py src/features.py
COPY src/candidate_predictor.py src/candidate_predictor.py
COPY src/predict.py src/predict.py
COPY api/__init__.py api/__init__.py
COPY api/schemas.py api/schemas.py
COPY api/main.py api/main.py
COPY artifacts/ artifacts/

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
