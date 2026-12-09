# 🛡️ Fraud Detection System

Progetto di studio sul rilevamento frodi, servito tramite **FastAPI** e containerizzato con **Docker**.

## 🎯 Obiettivo
L'obiettivo non è costruire il miglior modello di fraud detection, ma **approfondire un algoritmo o una tecnica alla volta** (a partire da **Isolation Forest**): come funziona, di che dati ha bisogno, quali sono i suoi limiti e come si comporta in contesti diversi rispetto ad altri approcci.

Per questo il cuore del progetto è un **harness di valutazione** comune: ogni detector viene addestrato e misurato sugli stessi split, con le stesse metriche, così che le differenze dipendano dall'algoritmo e non dal setup.

## Panoramica del Progetto
- **Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle, ULB): 284.807 transazioni, 0,17% frodi.
- **Contesti di valutazione:** split stratificato e split temporale (train sul passato, test sul futuro).
- **Detector:**
  - supervisionati: Logistic Regression, Random Forest;
  - non supervisionati: Isolation Forest, Extended Isolation Forest (tagli obliqui, via `isotree`), distanza di Mahalanobis.
- **Metriche:** PR-AUC, ROC-AUC, recall a precision ≥ 90%, e un costo di business (frode persa = importo, segnalazione = costo di revisione) con soglia scelta sul validation set.
- **API:** pipeline di training offline e endpoint di inferenza online.

## Stack Tecnologico
- **Linguaggio:** Python 3.12
- **Gestione Dipendenze:** [UV](https://astral.sh/uv)
- **Framework API:** [FastAPI](https://fastapi.tiangolo.com/)
- **Machine Learning:** Scikit-Learn, isotree, Joblib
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
uv sync                      # crea .venv con dipendenze, dev e benchmark (isotree richiede g++)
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
