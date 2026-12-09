from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraud_detection import config

TARGET = "Class"
TIME = "Time"
AMOUNT = "Amount"
FEATURES = [f"V{i}" for i in range(1, 29)] + [AMOUNT]


@dataclass(frozen=True)
class Dataset:
    # Time è tenuto fuori dalle feature: è un offset in secondi dall'inizio della
    # raccolta, utile per lo split temporale ma non generalizza a dati futuri.
    X: pd.DataFrame
    y: pd.Series
    time: pd.Series

    @property
    def amount(self) -> pd.Series:
        return self.X[AMOUNT]

    def subset(self, index: pd.Index) -> "Dataset":
        return Dataset(self.X.loc[index], self.y.loc[index], self.time.loc[index])


def load_creditcard(path: Path | None = None) -> Dataset:
    path = path or config.DATA_DIR / "creditcard.csv"
    df = pd.read_csv(path)

    missing = {TIME, TARGET, *FEATURES} - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti in {path}: {sorted(missing)}")

    return Dataset(X=df[FEATURES], y=df[TARGET].astype(int), time=df[TIME])
