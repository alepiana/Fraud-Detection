from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FEATURES, Dataset, load_creditcard


def make_creditcard_frame(
    n: int = 2000, fraud_rate: float = 0.05, seed: int = 0
) -> pd.DataFrame:
    """Dataset con lo schema Kaggle; le frodi sono spostate su V1..V3 così che
    sia supervisionati sia Isolation Forest abbiano un segnale da trovare."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.loc[y == 1, ["V1", "V2", "V3"]] += 4.0
    df["Amount"] = rng.exponential(80, size=n).round(2)
    df["Time"] = np.sort(rng.uniform(0, 172_800, size=n)).round()
    df["Class"] = y
    return df[["Time", *[c for c in FEATURES if c != "Amount"], "Amount", "Class"]]


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "creditcard.csv"
    make_creditcard_frame().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def dataset(csv_path: Path) -> Dataset:
    return load_creditcard(csv_path)
