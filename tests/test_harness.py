from fraud_detection.data import Dataset
from fraud_detection.detectors import default_detectors
from fraud_detection.harness import Context, default_contexts, run_benchmark
from fraud_detection.metrics import CostModel


def test_benchmark_runs_every_detector_on_every_context(dataset: Dataset) -> None:
    results = run_benchmark(
        dataset, default_detectors, default_contexts(), CostModel(), log=lambda _: None
    )
    assert len(results) == len(default_detectors()) * 2


def test_label_free_context_skips_supervised_detectors(dataset: Dataset) -> None:
    splitter = default_contexts()[0].splitter
    context = Context("no_labels", splitter, uses_labels=False)
    results = run_benchmark(
        dataset, default_detectors, [context], CostModel(), log=lambda _: None
    )
    assert set(results["detector"]) == {
        "isolation_forest",
        "extended_isolation_forest",
        "mahalanobis",
    }


def test_detectors_beat_random_on_separable_data(dataset: Dataset) -> None:
    results = run_benchmark(
        dataset,
        default_detectors,
        default_contexts(),
        CostModel(),
        log=lambda _: None,
    )
    # Frodi spostate di 4σ su 3 feature: tutti devono stare ben sopra il caso.
    assert (results["roc_auc"] > 0.8).all()
