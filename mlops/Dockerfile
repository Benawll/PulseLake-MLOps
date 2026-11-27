FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.30.0" \
    "lightgbm>=4.5.0,<4.7.0" \
    "scikit-learn>=1.5.0" \
    "pandas>=2.2.0" \
    "pyarrow>=17.0.0" \
    "joblib>=1.4.0" \
    "prometheus-client>=0.20.0"

COPY mlops/ /app/mlops/

ENV MODEL_PATH=/app/model/model.joblib
EXPOSE 8000

CMD ["uvicorn", "mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
