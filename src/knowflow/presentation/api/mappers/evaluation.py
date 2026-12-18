from collections.abc import Mapping
from typing import Any

from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics
from knowflow.presentation.api.schemas.v1.evaluation import (
    AnswerMetricsResponse,
    EvaluationComparisonResponse,
    EvaluationComparisonSummaryResponse,
    EvaluationComparisonThresholdsRequest,
    EvaluationRunCaseResultResponse,
    EvaluationRunResponse,
    EvaluationRunSummaryResponse,
    MetricComparisonResponse,
    RetrievalMetricsResponse,
)


def _to_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_json_value(item) for key, item in value.items()}

    if isinstance(value, tuple):
        return [_to_json_value(item) for item in value]

    return value


def _map_retrieval_metrics(
    metrics: RetrievalMetrics | None,
) -> RetrievalMetricsResponse | None:
    if metrics is None:
        return None

    return RetrievalMetricsResponse(
        recall=metrics.recall,
        precision=metrics.precision,
        mrr=metrics.mrr,
        ndcg=metrics.ndcg,
    )


def _map_answer_metrics(
    metrics: AnswerMetrics | None,
) -> AnswerMetricsResponse | None:
    if metrics is None:
        return None

    return AnswerMetricsResponse(
        faithfulness=metrics.faithfulness,
        answer_relevancy=metrics.answer_relevancy,
        citation_accuracy=metrics.citation_accuracy,
    )


def _map_run_case_result(
    result: EvaluationRunCaseResult,
) -> EvaluationRunCaseResultResponse:
    return EvaluationRunCaseResultResponse(
        id=result.id,
        evaluation_case_id=result.evaluation_case_id,
        status=result.status,
        retrieval_metrics=_map_retrieval_metrics(result.retrieval_metrics),
        answer_metrics=_map_answer_metrics(result.answer_metrics),
        error_type=result.error_type,
    )


def map_evaluation_run(run: EvaluationRun) -> EvaluationRunResponse:
    summary = run.summary

    return EvaluationRunResponse(
        id=run.id,
        organization_id=run.organization_id,
        dataset_id=run.dataset_id,
        dataset_version_id=run.dataset_version_id,
        mode=run.mode,
        status=run.status,
        config=_to_json_value(run.config.snapshot),
        results=[_map_run_case_result(result) for result in run.results],
        summary=(
            EvaluationRunSummaryResponse(
                total_cases=summary.total_cases,
                successful_cases=summary.successful_cases,
                failed_cases=summary.failed_cases,
                retrieval_case_count=summary.retrieval_case_count,
                answer_case_count=summary.answer_case_count,
                retrieval_metrics=_map_retrieval_metrics(summary.retrieval_metrics),
                answer_metrics=_map_answer_metrics(summary.answer_metrics),
            )
            if summary is not None
            else None
        ),
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


def map_evaluation_comparison(
    comparison: EvaluationComparison,
) -> EvaluationComparisonResponse:
    return EvaluationComparisonResponse(
        id=comparison.id,
        organization_id=comparison.organization_id,
        baseline_run_id=comparison.baseline_run_id,
        candidate_run_id=comparison.candidate_run_id,
        thresholds=EvaluationComparisonThresholdsRequest(
            recall=comparison.thresholds.recall,
            precision=comparison.thresholds.precision,
            mrr=comparison.thresholds.mrr,
            ndcg=comparison.thresholds.ndcg,
            faithfulness=comparison.thresholds.faithfulness,
            answer_relevancy=comparison.thresholds.answer_relevancy,
            citation_accuracy=comparison.thresholds.citation_accuracy,
        ),
        metrics={
            name: MetricComparisonResponse(
                baseline=metric.baseline_value,
                candidate=metric.candidate_value,
                difference=metric.difference,
                threshold=metric.threshold,
                status=metric.status,
            )
            for name, metric in comparison.metrics.items()
        },
        summary=EvaluationComparisonSummaryResponse(
            total_metrics=comparison.summary.total_metrics,
            comparable_metrics=comparison.summary.comparable_metrics,
            not_comparable_metrics=comparison.summary.not_comparable_metrics,
            regressions=comparison.summary.regressed_metrics,
            improvements=comparison.summary.improved_metrics,
            unchanged=comparison.summary.unchanged_metrics,
            status=comparison.summary.status,
        ),
        created_at=comparison.created_at,
    )
