import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_summary import (
    RetrievalEvaluationSummary,
)


def test_retrieval_evaluation_summary_is_created() -> None:
    summary = RetrievalEvaluationSummary(
        query_count=10,
        k=5,
        mean_recall=0.8,
        mean_precision=0.6,
        mean_mrr=0.9,
        mean_ndcg=0.85,
    )

    assert summary.query_count == 10
    assert summary.k == 5
    assert summary.mean_recall == 0.8
    assert summary.mean_precision == 0.6
    assert summary.mean_mrr == 0.9
    assert summary.mean_ndcg == 0.85


@pytest.mark.parametrize("query_count", [0, -1, True, 1.5])
def test_retrieval_evaluation_summary_rejects_invalid_query_count(
    query_count: int,
) -> None:
    with pytest.raises(ValueError, match="query_count must be a positive integer"):
        RetrievalEvaluationSummary(
            query_count=query_count,
            k=5,
            mean_recall=0.5,
            mean_precision=0.5,
            mean_mrr=0.5,
            mean_ndcg=0.5,
        )


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retrieval_evaluation_summary_rejects_invalid_k(k: int) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        RetrievalEvaluationSummary(
            query_count=1,
            k=k,
            mean_recall=0.5,
            mean_precision=0.5,
            mean_mrr=0.5,
            mean_ndcg=0.5,
        )


@pytest.mark.parametrize(
    ("metric_name", "value"),
    [
        ("mean_recall", -0.1),
        ("mean_precision", 1.1),
        ("mean_mrr", float("nan")),
        ("mean_ndcg", float("inf")),
        ("mean_ndcg", True),
        ("mean_recall", "0.5"),
    ],
)
def test_retrieval_evaluation_summary_rejects_invalid_metrics(
    metric_name: str,
    value: float,
) -> None:
    metrics = {
        "mean_recall": 0.5,
        "mean_precision": 0.5,
        "mean_mrr": 0.5,
        "mean_ndcg": 0.5,
    }
    metrics[metric_name] = value

    with pytest.raises(ValueError):
        RetrievalEvaluationSummary(
            query_count=1,
            k=5,
            **metrics,  # type: ignore[arg-type]
        )
