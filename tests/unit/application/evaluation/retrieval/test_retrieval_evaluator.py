import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_result import (
    RetrievalEvaluationResult,
)
from knowflow.application.evaluation.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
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


def test_retrieval_evaluator_returns_all_metrics(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    evaluator = RetrievalEvaluator()

    result = evaluator.evaluate(
        retrieved_chunk_ids=[
            "chunk-1",
            "chunk-3",
            "chunk-2",
            "chunk-4",
        ],
        evaluation_case=evaluation_case,
        k=3,
    )

    assert result.query_id == "query-1"
    assert result.k == 3
    assert result.recall == pytest.approx(2 / 3)
    assert result.precision == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx(1.0)
    assert 0.0 <= result.ndcg <= 1.0


def test_retrieval_evaluator_returns_zero_metrics_without_results(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    evaluator = RetrievalEvaluator()

    result = evaluator.evaluate(
        retrieved_chunk_ids=[],
        evaluation_case=evaluation_case,
        k=5,
    )

    assert result == RetrievalEvaluationResult(
        query_id="query-1",
        k=5,
        recall=0.0,
        precision=0.0,
        mrr=0.0,
        ndcg=0.0,
    )


def test_retrieval_evaluator_rejects_invalid_k(
    evaluation_case: RetrievalEvaluationCase,
) -> None:
    evaluator = RetrievalEvaluator()

    with pytest.raises(ValueError, match="k must be a positive integer"):
        evaluator.evaluate(
            retrieved_chunk_ids=["chunk-1"],
            evaluation_case=evaluation_case,
            k=0,
        )
