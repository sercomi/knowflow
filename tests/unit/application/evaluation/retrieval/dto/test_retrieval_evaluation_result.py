import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_result import (
    RetrievalEvaluationResult,
)


def test_retrieval_evaluation_result_is_created() -> None:
    result = RetrievalEvaluationResult(
        query_id="query-1",
        k=5,
        recall=0.8,
        precision=0.6,
        mrr=1.0,
        ndcg=0.9,
    )

    assert result.query_id == "query-1"
    assert result.k == 5
    assert result.recall == 0.8
    assert result.precision == 0.6
    assert result.mrr == 1.0
    assert result.ndcg == 0.9


@pytest.mark.parametrize(
    ("query_id", "k"),
    [
        ("", 5),
        ("   ", 5),
        ("query-1", 0),
        ("query-1", -1),
        ("query-1", True),
        ("query-1", 1.5),
    ],
)
def test_retrieval_evaluation_result_rejects_invalid_identity(
    query_id: str,
    k: int,
) -> None:
    with pytest.raises(ValueError):
        RetrievalEvaluationResult(
            query_id=query_id,
            k=k,
            recall=0.5,
            precision=0.5,
            mrr=0.5,
            ndcg=0.5,
        )


@pytest.mark.parametrize(
    ("metric_name", "value"),
    [
        ("recall", -0.1),
        ("recall", 1.1),
        ("precision", float("nan")),
        ("precision", float("inf")),
        ("mrr", float("-inf")),
        ("ndcg", True),
        ("ndcg", "0.5"),
    ],
)
def test_retrieval_evaluation_result_rejects_invalid_metrics(
    metric_name: str,
    value: float,
) -> None:
    metrics = {
        "recall": 0.5,
        "precision": 0.5,
        "mrr": 0.5,
        "ndcg": 0.5,
    }
    metrics[metric_name] = value

    with pytest.raises(ValueError):
        RetrievalEvaluationResult(
            query_id="query-1",
            k=5,
            **metrics,  # type: ignore[arg-type]
        )
