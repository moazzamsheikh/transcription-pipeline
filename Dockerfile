# --------------------------------------------------------------------------- #
# Stage 1 – Python dependencies (cached layer)
# --------------------------------------------------------------------------- #
FROM python:3.11-slim AS deps

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------------------------------- #
# Stage 2 – Application image
# --------------------------------------------------------------------------- #
FROM deps AS app

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser scripts/ ./scripts/

RUN mkdir -p /tmp/transcription/uploads && chown -R appuser:appuser /tmp/transcription

USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production

# DEEPGRAM_API_KEY must be supplied at runtime via --env or a secrets manager.
# Never bake it into the image.
ENV DEEPGRAM_API_KEY=""

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
