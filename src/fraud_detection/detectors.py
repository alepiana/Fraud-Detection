from typing import Any, Protocol

import numpy as np
import pandas as pd
from isotree import IsolationForest as IsoTreeForest
from sklearn.covariance import EmpiricalCovariance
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


class ExtendedIsolationForestDetector:
    """Extended Isolation Forest: ogni taglio è un iperpiano obliquo che combina
    `ndim` feature, invece di una soglia su una singola feature. Parametri di
    default = configurazione 'EIF' del paper originale, come indicata da isotree.
    """

    name = "extended_isolation_forest"
    requires_labels = False

    def __init__(self, ndim: int = 2, seed: int = 42, **params: Any) -> None:
        # Gli iperpiani combinano feature con coefficienti casuali: senza
        # standardizzazione dominerebbero le feature con scala maggiore (Amount).
        self.scaler = StandardScaler()
        self.model = IsoTreeForest(
            ndim=ndim,
            sample_size=params.pop("sample_size", 256),
            max_depth=params.pop("max_depth", 8),
            ntrees=params.pop("ntrees", 100),
            missing_action="fail",
            coefs="uniform",
            standardize_data=False,
            random_seed=seed,
            nthreads=-1,
            **params,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        self.model.fit(self.scaler.fit_transform(X))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        # isotree.predict restituisce già uno score "più alto = più anomalo".
        return np.asarray(self.model.predict(self.scaler.transform(X)))


class MahalanobisDetector:
    """Distanza dal centro dei dati pesata dalla covarianza: cattura le
    violazioni di correlazioni lineari tra feature. Invariante a trasformazioni
    affini, quindi non serve scalare."""

    name = "mahalanobis"
    requires_labels = False

    def __init__(self) -> None:
        # Stima classica, non robusta (MinCovDet): su questi dati la robusta
        # fitta solo il ~50% centrale e tratta le code legittime come anomalie.
        self.model = EmpiricalCovariance()

    def fit(self, X: pd.DataFrame, y: pd.Series | None) -> None:
        self.model.fit(X)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.mahalanobis(X))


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
        ExtendedIsolationForestDetector(seed=seed),
        MahalanobisDetector(),
    ]
