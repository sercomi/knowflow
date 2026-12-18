import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.metrics.mrr import (
    reciprocal_rank_at_k,
)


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


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        (["chunk-1", "chunk-2"], 1.0),
        (["chunk-3", "chunk-1"], 0.5),
        (["chunk-3", "unknown", "chunk-4"], 1 / 3),
        (["chunk-3", "unknown"], 0.0),
        ([], 0.0),
    ],
)
def test_reciprocal_rank_at_k(
    evaluation_case: RetrievalEvaluationCase,
    retrieved: list[str],
    expected: float,
) -> None:
    result = reciprocal_rank_at_k(
        retrieved,
        evaluation_case,
        k=5,
    )

    assert result == pytest.approx(expected)


def test_reciprocal_rank_at_k_ignores_results_after_k(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = reciprocal_rank_at_k(
        ["chunk-3", "chunk-4"],
        evaluation_case,
        k=1,
    )

    assert result == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_reciprocal_rank_at_k_rejects_invalid_k(
    evaluation_case: RetrievalEvaluationCase,
    k: int,
) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        reciprocal_rank_at_k(["chunk-1"], evaluation_case, k=k)


def test_reciprocal_rank_at_k_rejects_duplicate_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        reciprocal_rank_at_k(
            ["chunk-1", "chunk-1"],
            evaluation_case,
            k=2,
        )


def test_reciprocal_rank_at_k_rejects_empty_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        reciprocal_rank_at_k(
            ["chunk-1", "  "],
            evaluation_case,
            k=2,
        )
