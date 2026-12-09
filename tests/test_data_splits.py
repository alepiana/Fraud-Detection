from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.data import FEATURES, Dataset, load_creditcard
from fraud_detection.splits import Split, stratified_split, temporal_split


def test_load_excludes_time_and_target_from_features(dataset: Dataset) -> None:
    assert list(dataset.X.columns) == FEATURES
    assert set(dataset.y.unique()) == {0, 1}


def test_load_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [0], "Class": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Colonne mancanti"):
        load_creditcard(path)


def _assert_partition(data: Dataset, split: Split) -> None:
    parts = [split.train.X.index, split.val.X.index, split.test.X.index]
    assert sum(len(p) for p in parts) == len(data.X)
    assert len(parts[0].union(parts[1]).union(parts[2])) == len(data.X)


def test_stratified_split_preserves_fraud_rate(dataset: Dataset) -> None:
    split = stratified_split(dataset, seed=1)
    _assert_partition(dataset, split)
    rate = dataset.y.mean()
    for part in (split.train, split.val, split.test):
        assert part.y.mean() == pytest.approx(rate, abs=0.01)


def test_stratified_split_is_reproducible(dataset: Dataset) -> None:
    a, b = stratified_split(dataset, seed=7), stratified_split(dataset, seed=7)
    assert a.test.X.index.equals(b.test.X.index)


def test_temporal_split_has_no_future_leakage(dataset: Dataset) -> None:
    split = temporal_split(dataset)
    _assert_partition(dataset, split)
    assert split.train.time.max() <= split.val.time.min()
    assert split.val.time.max() <= split.test.time.min()
