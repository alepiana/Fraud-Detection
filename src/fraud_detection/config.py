import os
from pathlib import Path

# Root del repo (src/fraud_detection/config.py -> ../../). Rende i path indipendenti
# dalla directory da cui si lancia il comando. Override via variabili d'ambiente.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "fraud_model.joblib")
)
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", PROJECT_ROOT / "results"))
