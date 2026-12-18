from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


def test_create_success_result_with_retrieval_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(
            recall=1.0,
            precision=0.8,
            mrr=1.0,
            ndcg=0.9,
        ),
    )

    assert result.status == EvaluationRunCaseStatus.SUCCESS
    assert result.retrieval_metrics is not None
    assert result.answer_metrics is None
    assert result.error_type is None


def test_create_success_result_with_answer_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        answer_metrics=AnswerMetrics(
            faithfulness=0.9,
            answer_relevancy=0.8,
            citation_accuracy=1.0,
        ),
    )

    assert result.answer_metrics is not None
    assert result.retrieval_metrics is None


def test_create_success_result_with_both_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
    )

    assert result.retrieval_metrics is not None
    assert result.answer_metrics is not None


def test_success_result_rejects_error_type() -> None:
    with pytest.raises(ValueError, match="Successful case cannot have an error type"):
        EvaluationRunCaseResult(
            evaluation_case_id=uuid4(),
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
            error_type="GenerationError",
        )


def test_success_result_requires_at_least_one_metric() -> None:
    with pytest.raises(
        ValueError, match="Successful case must contain evaluation metrics"
    ):
        EvaluationRunCaseResult(
            evaluation_case_id=uuid4(),
            status=EvaluationRunCaseStatus.SUCCESS,
        )


def test_create_error_result_without_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.ERROR,
        error_type="RetrievalError",
    )

    assert result.status == EvaluationRunCaseStatus.ERROR
    assert result.retrieval_metrics is None
    assert result.answer_metrics is None
    assert result.error_type == "RetrievalError"


def test_create_error_result_preserves_successful_retrieval_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.ERROR,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        error_type="GenerationError",
    )

    assert result.status == EvaluationRunCaseStatus.ERROR
    assert result.retrieval_metrics is not None
    assert result.retrieval_metrics.recall == 1.0
    assert result.answer_metrics is None
    assert result.error_type == "GenerationError"


def test_create_error_result_preserves_successful_answer_metrics() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.ERROR,
        answer_metrics=AnswerMetrics(0.9, 0.8, 1.0),
        error_type="RetrievalError",
    )

    assert result.answer_metrics is not None
    assert result.retrieval_metrics is None


def test_error_result_requires_error_type() -> None:
    with pytest.raises(ValueError, match="Failed case requires an error type"):
        EvaluationRunCaseResult(
            evaluation_case_id=uuid4(),
            status=EvaluationRunCaseStatus.ERROR,
            retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        )


def test_error_result_rejects_empty_error_type() -> None:
    with pytest.raises(ValueError, match="Failed case requires an error type"):
        EvaluationRunCaseResult(
            evaluation_case_id=uuid4(),
            status=EvaluationRunCaseStatus.ERROR,
            retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
            error_type="   ",
        )


def test_error_type_is_normalized() -> None:
    result = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.ERROR,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
        error_type="  GenerationError  ",
    )

    assert result.error_type == "GenerationError"


def test_result_generates_unique_id() -> None:
    first = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
    )
    second = EvaluationRunCaseResult(
        evaluation_case_id=uuid4(),
        status=EvaluationRunCaseStatus.SUCCESS,
        retrieval_metrics=RetrievalMetrics(1.0, 0.8, 1.0, 0.9),
    )

    assert first.id != second.id
