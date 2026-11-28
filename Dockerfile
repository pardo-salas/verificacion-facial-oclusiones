# Imagen de inferencia: sólo código de serving + un modelo verificado por SHA-256.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MODEL_PATH=/app/model/model.joblib AUDIT_PATH=/app/audit/inference_audit.jsonl PORT=8080

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
ARG MODEL_FILE=artifacts/models/v2_lbp_regional.joblib
ARG MODEL_VERSION=dev
ENV MODEL_VERSION=${MODEL_VERSION}
COPY ${MODEL_FILE} model/model.joblib

RUN useradd --create-home --uid 10001 app && mkdir -p /app/audit && chown -R app /app/audit
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/health')"
CMD ["sh", "-c", "gunicorn -w 2 -b 0.0.0.0:${PORT} 'faceverif.serve:create_app()'"]
