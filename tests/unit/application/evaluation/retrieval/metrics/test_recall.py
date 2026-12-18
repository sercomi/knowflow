import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.metrics.recall import recall_at_k


@pytest.fixture
def evaluation_case() -> RetrievalEvaluationCase:
    return RetrievalEvaluationCase(
        query_id="query-1",
        relevance_by_chunk_id={
            "chunk-1": 3,
            "chunk-2": 2,
            "chunk-3": 0,
            "chunk-4": 1,
        },
    )


def test_recall_at_k_returns_fraction_of_relevant_chunks_retrieved(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = recall_at_k(
        ["chunk-1", "chunk-3", "chunk-4"],
        evaluation_case,
        k=3,
    )

    assert result == pytest.approx(2 / 3)


def test_recall_at_k_ignores_results_after_k(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = recall_at_k(
        ["chunk-3", "chunk-1", "chunk-4"],
        evaluation_case,
        k=2,
    )

    assert result == pytest.approx(1 / 3)


def test_recall_at_k_returns_zero_without_relevant_results(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = recall_at_k(
        ["chunk-3", "unknown-chunk"],
        evaluation_case,
        k=2,
    )

    assert result == 0.0


def test_recall_at_k_returns_zero_without_results(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    assert recall_at_k([], evaluation_case, k=5) == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_recall_at_k_rejects_invalid_k(
    evaluation_case: RetrievalEvaluationCase,
    k: int,
) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recall_at_k(["chunk-1"], evaluation_case, k=k)


def test_recall_at_k_rejects_duplicate_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        recall_at_k(
            ["chunk-1", "chunk-1"],
            evaluation_case,
            k=2,
        )


def test_recall_at_k_rejects_empty_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        recall_at_k(
            ["chunk-1", "  "],
            evaluation_case,
            k=2,
        )
