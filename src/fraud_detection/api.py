from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from fraud_detection import __version__, config


class Transaction(BaseModel):
    feature1: float
    feature2: float
    feature3: float
    feature4: float


class Prediction(BaseModel):
    is_fraud: bool
    probability: float


def create_app(model_path: Path = config.MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Un modello mancante non blocca l'avvio: /health lo segnala e /predict
        # risponde 503, invece di mandare il container in crash loop.
        app.state.model = joblib.load(model_path) if model_path.exists() else None
        yield

    app = FastAPI(title="Fraud Detection API", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model_loaded": request.app.state.model is not None,
        }

    @app.post("/predict")
    def predict(data: Transaction, request: Request) -> Prediction:
        model = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        x = np.array([[data.feature1, data.feature2, data.feature3, data.feature4]])
        proba = float(model.predict_proba(x)[0, 1])
        return Prediction(is_fraud=proba >= 0.5, probability=proba)

    return app


app = create_app()
