import math

import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.metrics.ndcg import ndcg_at_k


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


def test_ndcg_at_k_returns_one_for_ideal_ranking(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = ndcg_at_k(
        ["chunk-1", "chunk-2", "chunk-4", "chunk-3"],
        evaluation_case,
        k=4,
    )

    assert result == pytest.approx(1.0)


def test_ndcg_at_k_penalizes_suboptimal_ranking(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = ndcg_at_k(
        ["chunk-4", "chunk-2", "chunk-1"],
        evaluation_case,
        k=3,
    )

    ideal_dcg = 7 + 3 / math.log2(3) + 1 / math.log2(4)
    expected_dcg = 1 + 3 / math.log2(3) + 7 / math.log2(4)

    assert result == pytest.approx(expected_dcg / ideal_dcg)


def test_ndcg_at_k_treats_unknown_chunks_as_irrelevant(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = ndcg_at_k(
        ["unknown-chunk", "chunk-1"],
        evaluation_case,
        k=2,
    )

    expected_dcg = 7 / math.log2(3)
    ideal_dcg = 7 + 3 / math.log2(3)

    assert result == pytest.approx(expected_dcg / ideal_dcg)


def test_ndcg_at_k_returns_zero_without_results(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    assert ndcg_at_k([], evaluation_case, k=5) == 0.0


def test_ndcg_at_k_ignores_results_after_k(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    result = ndcg_at_k(
        ["chunk-3", "chunk-1", "chunk-2"],
        evaluation_case,
        k=1,
    )

    assert result == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_ndcg_at_k_rejects_invalid_k(
    evaluation_case: RetrievalEvaluationCase,
    k: int,
) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        ndcg_at_k(["chunk-1"], evaluation_case, k=k)


def test_ndcg_at_k_rejects_duplicate_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot contain duplicates"):
        ndcg_at_k(
            ["chunk-1", "chunk-1"],
            evaluation_case,
            k=2,
        )


def test_ndcg_at_k_rejects_empty_chunk_ids(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        ndcg_at_k(
            ["chunk-1", "  "],
            evaluation_case,
            k=2,
        )
