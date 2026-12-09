from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Detector(Protocol):
    """Interfaccia comune: score() più alto = transazione più sospetta."""

    name: str
    requires_labels: bool

    def fit(self, X: pd.DataFrame, y: pd.Series | None) -> None: ...

    def score(self, X: pd.DataFrame) -> np.ndarray: ...


class SupervisedDetector:
    requires_labels = True

    def __init__(self, name: str, estimator: Any) -> None:
        self.name = name
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        if y is None:
            raise ValueError(f"{self.name} richiede le etichette")
        self.estimator.fit(X, y)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(X)[:, 1])


class IsolationForestDetector:
    name = "isolation_forest"
    requires_labels = False

    def __init__(self, seed: int = 42, **params: Any) -> None:
        self.model = IsolationForest(random_state=seed, n_jobs=-1, **params)

    def fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        self.model.fit(X)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        # score_samples: più basso = più anomalo. Invertito per rispettare
        # la convenzione comune.
        return np.asarray(-self.model.score_samples(X))


def default_detectors(seed: int = 42) -> list[Detector]:
    return [
        SupervisedDetector(
            "logistic_regression",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ),
        SupervisedDetector(
            "random_forest",
            RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        ),
        IsolationForestDetector(seed=seed),
    ]
