from dataclasses import replace
from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison


def create_comparison(
    *,
    metrics: dict[str, MetricComparison] | None = None,
    summary: EvaluationComparisonSummary | None = None,
) -> EvaluationComparison:
    comparison_metrics = (
        metrics
        if metrics is not None
        else {
            "recall": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.9,
                difference=0.1,
                threshold=0.02,
                status=MetricComparisonStatus.IMPROVED,
            ),
            "precision": MetricComparison(
                baseline_value=0.8,
                candidate_value=0.8,
                difference=0.0,
                threshold=0.02,
                status=MetricComparisonStatus.UNCHANGED,
            ),
        }
    )

    comparison_summary = summary or EvaluationComparisonSummary(
        total_metrics=2,
        comparable_metrics=2,
        improved_metrics=1,
        regressed_metrics=0,
        unchanged_metrics=1,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.IMPROVED,
    )

    return EvaluationComparison(
        organization_id=uuid4(),
        baseline_run_id=uuid4(),
        candidate_run_id=uuid4(),
        thresholds=EvaluationComparisonThresholds(),
        metrics=comparison_metrics,
        summary=comparison_summary,
    )


def test_create_evaluation_comparison() -> None:
    comparison = create_comparison()

    assert len(comparison.metrics) == 2
    assert comparison.summary.improved_metrics == 1


def test_reject_comparing_run_with_itself() -> None:
    run_id = uuid4()

    with pytest.raises(ValueError, match="itself"):
        EvaluationComparison(
            organization_id=uuid4(),
            baseline_run_id=run_id,
            candidate_run_id=run_id,
            thresholds=EvaluationComparisonThresholds(),
            metrics={
                "recall": MetricComparison(
                    baseline_value=0.8,
                    candidate_value=0.9,
                    difference=0.1,
                    threshold=0.02,
                    status=MetricComparisonStatus.IMPROVED,
                )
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


def test_metrics_are_immutable() -> None:
    comparison = create_comparison()
    metrics = comparison.metrics

    with pytest.raises(TypeError):
        metrics["recall"] = metrics["precision"]  # type: ignore[index]


def test_reject_empty_metrics() -> None:
    with pytest.raises(ValueError, match="must contain metrics"):
        create_comparison(metrics={})


def test_reject_summary_with_inconsistent_total() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=3,
        comparable_metrics=3,
        improved_metrics=1,
        regressed_metrics=0,
        unchanged_metrics=2,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.IMPROVED,
    )

    with pytest.raises(ValueError, match="total metrics"):
        create_comparison(summary=summary)


def test_reject_summary_with_inconsistent_status_counts() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=2,
        comparable_metrics=2,
        improved_metrics=1,
        regressed_metrics=1,
        unchanged_metrics=0,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.REGRESSION_DETECTED,
    )

    with pytest.raises(ValueError, match="regression count"):
        create_comparison(summary=summary)


def test_reject_invalid_metric_entry() -> None:
    with pytest.raises(ValueError, match="Invalid metric comparison entries"):
        create_comparison(metrics={"": create_comparison().metrics["recall"]})


def test_reject_metric_threshold_different_from_configuration() -> None:
    comparison = create_comparison()
    thresholds = replace(
        comparison.thresholds,
        recall=comparison.metrics["recall"].threshold + 0.01,
    )

    with pytest.raises(
        ValueError,
        match="Threshold for metric 'recall' does not match configured threshold",
    ):
        replace(comparison, thresholds=thresholds)
