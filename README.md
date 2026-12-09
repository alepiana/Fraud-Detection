# 🛡️ Fraud Detection System

Un sistema di rilevamento frodi end-to-end basato su Machine Learning, servito tramite **FastAPI** e containerizzato con **Docker**.

## Panoramica del Progetto
Il progetto analizza le transazioni finanziarie per identificare pattern sospetti. Include una pipeline di addestramento (Offline) e un'interfaccia API (Online) per ottenere previsioni in tempo reale.

## Stack Tecnologico
- **Linguaggio:** Python 3.12
- **Gestione Dipendenze:** [UV](https://astral.sh/uv)
- **Framework API:** [FastAPI](https://fastapi.tiangolo.com/)
- **Machine Learning:** Scikit-Learn (Random Forest), Joblib
- **Containerizzazione:** Docker & Docker Compose
- **Qualità del Codice:** Ruff (Linting), Mypy (Static Typing), Pre-commit

## 📂 Struttura della Repo
- `src/fraud_detection/train.py`: training del modello (CLI `fraud-train`).
- `src/fraud_detection/api.py`: API FastAPI (`/health`, `/predict`).
- `src/fraud_detection/harness.py`: benchmark di detector su più contesti (CLI `fraud-benchmark`); usa `data.py`, `splits.py`, `detectors.py`, `metrics.py`.
- `src/fraud_detection/config.py`: path di dati e modello (override con `DATA_DIR`, `MODEL_PATH`).
- `tests/`: test dell'API.
- `data/`: dataset (non versionato; es. `data/creditcard.csv` da Kaggle).
- `models/`: modelli addestrati (non versionati).

## 🚦 Come Iniziare

### Prerequisiti
`uv` e Docker.

### Sviluppo locale
```bash
uv sync                      # crea .venv con dipendenze + dev
uv run pre-commit install    # hook ruff + mypy
uv run fraud-train           # addestra e salva models/fraud_model.joblib
uv run fraud-benchmark       # confronta i detector su data/creditcard.csv -> results/
uv run uvicorn fraud_detection.api:app --reload
uv run pytest
```

### Docker
Il modello non è incluso nell'immagine: va addestrato prima e viene montato da `./models`.
```bash
uv run fraud-train
docker compose up --build
curl localhost:8000/health
```
