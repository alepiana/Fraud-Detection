from collections.abc import Callable
from dataclasses import dataclass

from sklearn.model_selection import train_test_split

from fraud_detection.data import Dataset


@dataclass(frozen=True)
class Split:
    # train: fit del modello; val: scelta della soglia; test: metriche finali.
    train: Dataset
    val: Dataset
    test: Dataset


Splitter = Callable[[Dataset], Split]


def stratified_split(
    data: Dataset, val_size: float = 0.2, test_size: float = 0.2, seed: int = 42
) -> Split:
    idx = data.X.index
    train_val_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=data.y, random_state=seed
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        stratify=data.y.loc[train_val_idx],
        random_state=seed,
    )
    return Split(data.subset(train_idx), data.subset(val_idx), data.subset(test_idx))


def temporal_split(
    data: Dataset, val_size: float = 0.2, test_size: float = 0.2
) -> Split:
    """Train sul passato, val e test sul futuro: niente informazione dal futuro."""
    order = data.time.sort_values(kind="stable").index
    n = len(order)
    train_end = int(n * (1 - val_size - test_size))
    val_end = int(n * (1 - test_size))
    return Split(
        data.subset(order[:train_end]),
        data.subset(order[train_end:val_end]),
        data.subset(order[val_end:]),
    )
