from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


@dataclass(frozen=True)
class CostModel:
    """Costo di business: una frode non intercettata costa il suo importo,
    ogni transazione segnalata (vera o falsa) costa una revisione manuale."""

    review_cost: float = 5.0

    def total(
        self, y_true: np.ndarray, flagged: np.ndarray, amount: np.ndarray
    ) -> float:
        missed = (y_true == 1) & ~flagged
        return float(amount[missed].sum() + flagged.sum() * self.review_cost)


def recall_at_precision(
    y_true: np.ndarray, scores: np.ndarray, min_precision: float
) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    feasible = recall[precision >= min_precision]
    return float(feasible.max()) if feasible.size else 0.0


def best_threshold(
    y_true: np.ndarray, scores: np.ndarray, amount: np.ndarray, cost: CostModel
) -> float:
    """Soglia che minimizza il costo. Si calcola sul validation set, mai sul test."""
    candidates = np.unique(scores)
    # Su dataset grandi bastano i quantili: stessa soglia a meno di dettagli,
    # costo O(k·n) invece di O(n²).
    if candidates.size > 2000:
        candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 2001)))
    costs = [cost.total(y_true, scores >= t, amount) for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def threshold_free_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_p90": recall_at_precision(y_true, scores, 0.9),
    }


def threshold_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    amount: np.ndarray,
    threshold: float,
    cost: CostModel,
) -> dict[str, float]:
    flagged = scores >= threshold
    tp = int(((y_true == 1) & flagged).sum())
    n_flagged = int(flagged.sum())
    n_fraud = int((y_true == 1).sum())
    no_model_cost = float(amount[y_true == 1].sum())
    total = cost.total(y_true, flagged, amount)
    return {
        "threshold": threshold,
        "precision": tp / n_flagged if n_flagged else 0.0,
        "recall": tp / n_fraud if n_fraud else 0.0,
        "flagged": n_flagged,
        "cost": total,
        "cost_no_model": no_model_cost,
        "savings_pct": 1 - total / no_model_cost if no_model_cost else 0.0,
    }
