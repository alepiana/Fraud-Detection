FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/fraud_model.joblib

WORKDIR /app

# Dipendenze in un layer separato: si ricostruisce solo se cambia il lockfile
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project --no-cache

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-cache

RUN useradd --create-home appuser
USER appuser

# Il modello non è nell'immagine: va montato in /app/models (vedi docker-compose.yml)
EXPOSE 8000
CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
