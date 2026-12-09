import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection import config
from fraud_detection.data import Dataset, load_creditcard
from fraud_detection.detectors import Detector, default_detectors
from fraud_detection.metrics import (
    CostModel,
    best_threshold,
    threshold_free_metrics,
    threshold_metrics,
)
from fraud_detection.splits import Split, Splitter, stratified_split, temporal_split


@dataclass(frozen=True)
class Context:
    """Scenario di valutazione: come si dividono i dati e se il modello vede le
    etichette in training. Val e test sono sempre etichettati: servono a scegliere
    la soglia e a misurare."""

    name: str
    splitter: Splitter
    uses_labels: bool


def default_contexts(seed: int = 42) -> list[Context]:
    def stratified(d: Dataset) -> Split:
        return stratified_split(d, seed=seed)

    # I detector non supervisionati ignorano comunque le etichette, quindi qui li
    # confrontiamo sugli stessi split dei supervisionati. Context con
    # uses_labels=False serve per scenari in cui le etichette di train mancano.
    return [
        Context("stratified", stratified, uses_labels=True),
        Context("temporal", temporal_split, uses_labels=True),
    ]


def evaluate(
    detector: Detector, context: Context, data: Dataset, cost: CostModel
) -> dict[str, Any]:
    split = context.splitter(data)

    start = time.perf_counter()
    detector.fit(split.train.X, split.train.y if context.uses_labels else None)
    fit_seconds = time.perf_counter() - start

    val_scores = detector.score(split.val.X)
    threshold = best_threshold(
        split.val.y.to_numpy(), val_scores, split.val.amount.to_numpy(), cost
    )

    y_test = split.test.y.to_numpy()
    test_scores = detector.score(split.test.X)
    return {
        "context": context.name,
        "detector": detector.name,
        **threshold_free_metrics(y_test, test_scores),
        **threshold_metrics(
            y_test, test_scores, split.test.amount.to_numpy(), threshold, cost
        ),
        "fit_seconds": fit_seconds,
    }


def run_benchmark(
    data: Dataset,
    detector_factory: Callable[[], Sequence[Detector]],
    contexts: Sequence[Context],
    cost: CostModel,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    rows = []
    for context in contexts:
        # Istanze nuove per ogni contesto: nessuno stato fittato condiviso.
        for detector in detector_factory():
            if detector.requires_labels and not context.uses_labels:
                continue
            log(f"[{context.name}] {detector.name}...")
            rows.append(evaluate(detector, context, data, cost))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Confronto tra detector e contesti")
    parser.add_argument("--data", type=Path, default=config.DATA_DIR / "creditcard.csv")
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--review-cost", type=float, default=CostModel.review_cost)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_creditcard(args.data)
    results = run_benchmark(
        data,
        lambda: default_detectors(args.seed),
        default_contexts(args.seed),
        CostModel(review_cost=args.review_cost),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.csv"
    results.to_csv(out, index=False)

    with pd.option_context("display.width", 200, "display.precision", 3):
        print(
            results.drop(columns=["cost_no_model", "threshold"]).to_string(index=False)
        )
    print(f"\nRisultati salvati in {out}")


if __name__ == "__main__":
    main()
