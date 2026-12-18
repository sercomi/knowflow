from unittest.mock import MagicMock

import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_summary import (
    RetrievalEvaluationSummary,
)
from knowflow.application.evaluation.retrieval.retrieval_evaluation_runner import (
    RetrievalEvaluationRunner,
)


@pytest.fixture
def evaluation_cases() -> list[RetrievalEvaluationCase]:
    return [
        RetrievalEvaluationCase(
            query_id="query-1",
            relevance_by_chunk_id={"chunk-1": 3, "chunk-2": 1},
        ),
        RetrievalEvaluationCase(
            query_id="query-2",
            relevance_by_chunk_id={"chunk-3": 2, "chunk-4": 0},
        ),
    ]


def test_retrieval_evaluation_runner_aggregates_metrics(
    evaluation_cases: list[RetrievalEvaluationCase],
) -> None:
    evaluator = MagicMock()

    evaluator.evaluate.side_effect = [
        MagicMock(
            recall=1.0,
            precision=0.5,
            mrr=1.0,
            ndcg=0.9,
        ),
        MagicMock(
            recall=0.5,
            precision=1.0,
            mrr=0.5,
            ndcg=0.7,
        ),
    ]

    runner = RetrievalEvaluationRunner(evaluator)

    result = runner.evaluate(
        evaluation_cases=evaluation_cases,
        retrieved_chunk_ids_by_query={
            "query-1": ["chunk-1", "unknown"],
            "query-2": ["chunk-4", "chunk-3"],
        },
        k=5,
    )

    assert result == RetrievalEvaluationSummary(
        query_count=2,
        k=5,
        mean_recall=0.75,
        mean_precision=0.75,
        mean_mrr=0.75,
        mean_ndcg=0.8,
    )

    assert evaluator.evaluate.call_count == 2


def test_retrieval_evaluation_runner_rejects_empty_dataset() -> None:
    runner = RetrievalEvaluationRunner(MagicMock())

    with pytest.raises(ValueError, match="evaluation_cases cannot be empty"):
        runner.evaluate([], {}, k=5)


def test_retrieval_evaluation_runner_rejects_duplicate_query_ids() -> None:
    case = RetrievalEvaluationCase(
        query_id="query-1",
        relevance_by_chunk_id={"chunk-1": 3},
    )
    runner = RetrievalEvaluationRunner(MagicMock())

    with pytest.raises(ValueError, match="duplicate query IDs"):
        runner.evaluate(
            [case, case],
            {"query-1": ["chunk-1"]},
            k=5,
        )


@pytest.mark.parametrize(
    ("cases", "retrieved"),
    [
        (
            [
                RetrievalEvaluationCase(
                    query_id="query-1",
                    relevance_by_chunk_id={"chunk-1": 3},
                )
            ],
            {},
        ),
        (
            [
                RetrievalEvaluationCase(
                    query_id="query-1",
                    relevance_by_chunk_id={"chunk-1": 3},
                )
            ],
            {
                "query-1": ["chunk-1"],
                "query-2": ["chunk-2"],
            },
        ),
    ],
)
def test_retrieval_evaluation_runner_rejects_mismatched_query_ids(
    cases: list[RetrievalEvaluationCase],
    retrieved: dict[str, list[str]],
) -> None:
    runner = RetrievalEvaluationRunner(MagicMock())

    with pytest.raises(ValueError, match="exactly the evaluation query IDs"):
        runner.evaluate(cases, retrieved, k=5)


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retrieval_evaluation_runner_rejects_invalid_k(k: int) -> None:
    runner = RetrievalEvaluationRunner(MagicMock())

    with pytest.raises(ValueError, match="k must be a positive integer"):
        runner.evaluate(
            [
                RetrievalEvaluationCase(
                    query_id="query-1",
                    relevance_by_chunk_id={"chunk-1": 3},
                )
            ],
            {"query-1": ["chunk-1"]},
            k=k,
        )
