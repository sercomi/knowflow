from uuid import uuid4

from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics
from knowflow.presentation.api.mappers.evaluation import (
    map_evaluation_comparison,
    map_evaluation_run,
)


def test_map_evaluation_run():
    organization_id = uuid4()
    dataset_id = uuid4()
    dataset_version_id = uuid4()

    run = EvaluationRun(
        organization_id=organization_id,
        dataset_id=dataset_id,
        dataset_version_id=dataset_version_id,
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig(
            snapshot={
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        ),
        expected_case_ids=frozenset({uuid4()}),
    )

    response = map_evaluation_run(run)

    assert response.id == run.id
    assert response.organization_id == organization_id
    assert response.dataset_id == dataset_id
    assert response.dataset_version_id == dataset_version_id
    assert response.mode == EvaluationRunMode.FULL
    assert response.status == run.status
    assert response.config == {
        "retrieval": {"top_k": 5},
        "generation": {
            "model": "gpt-4.1-mini",
            "model_context_window": 128000,
            "max_context_tokens": 8000,
            "max_output_tokens": 2000,
            "temperature": 0.0,
        },
    }
    assert response.results == []
    assert response.summary is None
    assert response.created_at == run.created_at
    assert response.completed_at is None


def test_map_evaluation_comparison():
    organization_id = uuid4()
    baseline_run_id = uuid4()
    candidate_run_id = uuid4()
    thresholds = EvaluationComparisonThresholds()

    comparison = EvaluationComparison(
        organization_id=organization_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        thresholds=thresholds,
        metrics={
            "recall": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.9,
                difference=0.1,
                threshold=thresholds.recall,
                status=MetricComparisonStatus.IMPROVED,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=1,
            comparable_metrics=1,
            improved_metrics=1,
            regressed_metrics=0,
            unchanged_metrics=0,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.IMPROVED,
        ),
    )

    response = map_evaluation_comparison(comparison)

    assert response.id == comparison.id
    assert response.organization_id == organization_id
    assert response.baseline_run_id == baseline_run_id
    assert response.candidate_run_id == candidate_run_id
    assert response.thresholds.recall == thresholds.recall
    assert response.metrics["recall"].baseline == 0.8
    assert response.metrics["recall"].candidate == 0.9
    assert response.metrics["recall"].difference == 0.1
    assert response.metrics["recall"].threshold == thresholds.recall
    assert response.metrics["recall"].status == MetricComparisonStatus.IMPROVED
    assert response.summary.total_metrics == 1
    assert response.summary.improvements == 1
    assert response.summary.status == EvaluationComparisonStatus.IMPROVED
    assert response.created_at == comparison.created_at


def test_map_evaluation_run_with_results_and_summary():
    organization_id = uuid4()
    dataset_id = uuid4()
    dataset_version_id = uuid4()
    case_id = uuid4()

    retrieval_metrics = RetrievalMetrics(
        recall=0.9,
        precision=0.8,
        mrr=0.85,
        ndcg=0.88,
    )
    answer_metrics = AnswerMetrics(
        faithfulness=0.95,
        answer_relevancy=0.9,
        citation_accuracy=0.85,
    )

    run = EvaluationRun(
        organization_id=organization_id,
        dataset_id=dataset_id,
        dataset_version_id=dataset_version_id,
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig(
            snapshot={
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        ),
        expected_case_ids=frozenset({case_id}),
    )

    result = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.SUCCESS,
            retrieval_metrics=retrieval_metrics,
            answer_metrics=answer_metrics,
        ),
    )

    response = map_evaluation_run(result)

    assert response.status == EvaluationRunStatus.COMPLETED
    assert response.completed_at is not None
    assert len(response.results) == 1

    case_response = response.results[0]
    assert case_response.evaluation_case_id == case_id
    assert case_response.status == EvaluationRunCaseStatus.SUCCESS.value
    assert case_response.retrieval_metrics is not None
    assert case_response.retrieval_metrics.recall == 0.9
    assert case_response.retrieval_metrics.precision == 0.8
    assert case_response.answer_metrics is not None
    assert case_response.answer_metrics.faithfulness == 0.95
    assert case_response.answer_metrics.citation_accuracy == 0.85

    assert response.summary is not None
    assert response.summary.total_cases == 1
    assert response.summary.successful_cases == 1
    assert response.summary.failed_cases == 0
    assert response.summary.retrieval_case_count == 1
    assert response.summary.answer_case_count == 1
    assert response.summary.retrieval_metrics is not None
    assert response.summary.retrieval_metrics.recall == 0.9
    assert response.summary.answer_metrics is not None
    assert response.summary.answer_metrics.faithfulness == 0.95


def test_map_evaluation_run_with_case_error():
    organization_id = uuid4()
    case_id = uuid4()

    run = EvaluationRun(
        organization_id=organization_id,
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=EvaluationRunConfig(
            snapshot={
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        ),
        expected_case_ids=frozenset({case_id}),
    )

    result = run.add_result(
        EvaluationRunCaseResult(
            evaluation_case_id=case_id,
            status=EvaluationRunCaseStatus.ERROR,
            error_type="LLMProviderUnavailableError",
        ),
    )

    response = map_evaluation_run(result)

    assert response.status == EvaluationRunStatus.COMPLETED_WITH_ERRORS
    assert len(response.results) == 1
    assert response.results[0].status == EvaluationRunCaseStatus.ERROR.value
    assert response.results[0].error_type == "LLMProviderUnavailableError"
    assert response.results[0].retrieval_metrics is None
    assert response.results[0].answer_metrics is None

    assert response.summary is not None
    assert response.summary.total_cases == 1
    assert response.summary.successful_cases == 0
    assert response.summary.failed_cases == 1
    assert response.summary.retrieval_case_count == 0
    assert response.summary.answer_case_count == 0
    assert response.summary.retrieval_metrics is None
    assert response.summary.answer_metrics is None


def test_map_evaluation_comparison_with_non_comparable_metrics():
    organization_id = uuid4()
    baseline_run_id = uuid4()
    candidate_run_id = uuid4()
    thresholds = EvaluationComparisonThresholds()

    comparison = EvaluationComparison(
        organization_id=organization_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        thresholds=thresholds,
        metrics={
            "recall": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.9,
                difference=0.1,
                threshold=thresholds.recall,
                status=MetricComparisonStatus.IMPROVED,
            ),
            "precision": MetricComparison(
                baseline_value=None,
                candidate_value=None,
                difference=None,
                threshold=thresholds.precision,
                status=MetricComparisonStatus.NOT_COMPARABLE,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=2,
            comparable_metrics=1,
            improved_metrics=1,
            regressed_metrics=0,
            unchanged_metrics=0,
            not_comparable_metrics=1,
            status=EvaluationComparisonStatus.PARTIALLY_COMPARABLE,
        ),
    )

    response = map_evaluation_comparison(comparison)

    recall = response.metrics["recall"]
    assert recall.baseline == 0.8
    assert recall.candidate == 0.9
    assert recall.difference == 0.1
    assert recall.status == MetricComparisonStatus.IMPROVED

    precision = response.metrics["precision"]
    assert precision.baseline is None
    assert precision.candidate is None
    assert precision.difference is None
    assert precision.status == MetricComparisonStatus.NOT_COMPARABLE
    assert precision.threshold == thresholds.precision

    assert response.summary.total_metrics == 2
    assert response.summary.comparable_metrics == 1
    assert response.summary.not_comparable_metrics == 1
    assert response.summary.improvements == 1
    assert response.summary.status == EvaluationComparisonStatus.PARTIALLY_COMPARABLE


def test_map_evaluation_comparison_with_regression():
    thresholds = EvaluationComparisonThresholds()

    comparison = EvaluationComparison(
        organization_id=uuid4(),
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=thresholds,
        metrics={
            "recall": MetricComparison(
                baseline_value=0.9,
                candidate_value=0.8,
                difference=-0.1,
                threshold=thresholds.recall,
                status=MetricComparisonStatus.REGRESSION,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=1,
            comparable_metrics=1,
            improved_metrics=0,
            regressed_metrics=1,
            unchanged_metrics=0,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.REGRESSION_DETECTED,
        ),
    )

    response = map_evaluation_comparison(comparison)

    assert response.metrics["recall"].status == MetricComparisonStatus.REGRESSION
    assert response.metrics["recall"].difference == -0.1
    assert response.summary.regressions == 1
    assert response.summary.improvements == 0
    assert response.summary.status == EvaluationComparisonStatus.REGRESSION_DETECTED


def test_map_evaluation_comparison_with_unchanged_metrics():
    thresholds = EvaluationComparisonThresholds()

    comparison = EvaluationComparison(
        organization_id=uuid4(),
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=thresholds,
        metrics={
            "recall": MetricComparison(
                baseline_value=0.85,
                candidate_value=0.85,
                difference=0.0,
                threshold=thresholds.recall,
                status=MetricComparisonStatus.UNCHANGED,
            ),
        },
        summary=EvaluationComparisonSummary(
            total_metrics=1,
            comparable_metrics=1,
            improved_metrics=0,
            regressed_metrics=0,
            unchanged_metrics=1,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.UNCHANGED,
        ),
    )

    response = map_evaluation_comparison(comparison)

    assert response.metrics["recall"].status == MetricComparisonStatus.UNCHANGED
    assert response.metrics["recall"].difference == 0.0
    assert response.summary.unchanged == 1
    assert response.summary.status == EvaluationComparisonStatus.UNCHANGED


def test_map_evaluation_run_with_cancelled_status():
    run = EvaluationRun(
        organization_id=uuid4(),
        dataset_id=uuid4(),
        dataset_version_id=uuid4(),
        mode=EvaluationRunMode.FULL,
        config=EvaluationRunConfig(
            snapshot={
                "retrieval": {"top_k": 5},
                "generation": {
                    "model": "gpt-4.1-mini",
                    "model_context_window": 128000,
                    "max_context_tokens": 8000,
                    "max_output_tokens": 2000,
                    "temperature": 0.0,
                },
            },
        ),
        expected_case_ids=frozenset({uuid4()}),
    )

    cancelled_run = run.cancel()

    response = map_evaluation_run(cancelled_run)

    assert response.status == EvaluationRunStatus.CANCELLED
    assert response.completed_at is not None
    assert response.results == []
    assert response.summary is None
