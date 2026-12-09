import numpy as np
import pytest

from fraud_detection.metrics import (
    CostModel,
    best_threshold,
    recall_at_precision,
    threshold_metrics,
)

Y = np.array([0, 0, 0, 1, 1])
AMOUNT = np.array([10.0, 10.0, 10.0, 100.0, 200.0])


def test_cost_counts_missed_frauds_and_reviews() -> None:
    flagged = np.array([True, False, False, True, False])
    # frode da 200 mancata + 2 revisioni da 5
    assert CostModel(review_cost=5).total(Y, flagged, AMOUNT) == 210.0


def test_recall_at_precision() -> None:
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.3])
    # flaggando le 3 più alte: precision 2/3, recall 1
    assert recall_at_precision(Y, scores, 0.5) == pytest.approx(1.0)
    # negativi in cima: nessuna soglia raggiunge precision 0.5
    assert recall_at_precision(Y, np.array([0.9, 0.8, 0.7, 0.2, 0.1]), 0.5) == 0.0


def test_best_threshold_separates_perfect_scores() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    cost = CostModel(review_cost=1)
    t = best_threshold(Y, scores, AMOUNT, cost)
    m = threshold_metrics(Y, scores, AMOUNT, t, cost)
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["cost"] == 2.0
    assert m["savings_pct"] == pytest.approx(1 - 2 / 300)
