from shopassist.gates import Thresholds, score_gate, sufficiency_gate
from shopassist.types import Retrieval


def retrieval(*, hits=None, dense_top=0.0, coverage=0.0, bm25_hits=1, mode="hybrid"):
    return Retrieval(
        hits=hits if hits is not None else [object()],
        mode=mode,
        coverage=coverage,
        bm25_hits=bm25_hits,
        bm25_top=1.0,
        dense_top=dense_top,
        dense_margin=0.1 if dense_top is not None else None,
    )


def test_fr04_empty_retrieval_fails_before_generation():
    assert score_gate(retrieval(hits=[]), Thresholds()).verdict == "FAIL:no_results"


def test_fr04_dense_threshold_branches():
    thresholds = Thresholds()
    assert score_gate(retrieval(dense_top=0.61), thresholds).passed
    assert score_gate(retrieval(dense_top=0.57, coverage=0.45), thresholds).verdict == "PASS:dense_lo+coverage"
    assert not score_gate(retrieval(dense_top=0.57, coverage=0.2), thresholds).passed
    assert not score_gate(retrieval(dense_top=0.50, coverage=1.0), thresholds).passed


def test_fr04_bm25_threshold_uses_hits_and_coverage():
    thresholds = Thresholds(coverage_min=0.4)
    assert score_gate(retrieval(mode="bm25", dense_top=None, coverage=0.5), thresholds).passed
    assert not score_gate(retrieval(mode="bm25", dense_top=None, coverage=0.2), thresholds).passed
    assert not score_gate(retrieval(mode="bm25", dense_top=None, bm25_hits=0, coverage=1.0), thresholds).passed


def test_fr06_only_explicit_true_passes_sufficiency_gate():
    assert sufficiency_gate(True)
    assert not sufficiency_gate(False)
    assert not sufficiency_gate(None)
