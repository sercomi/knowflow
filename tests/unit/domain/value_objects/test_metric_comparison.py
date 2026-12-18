import pytest

from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison


def test_create_comparable_metric() -> None:
    comparison = MetricComparison(
        baseline_value=0.8,
        candidate_value=0.9,
        difference=0.1,
        threshold=0.02,
        status=MetricComparisonStatus.IMPROVED,
    )

    assert comparison.difference == pytest.approx(0.1)


def test_create_non_comparable_metric() -> None:
    comparison = MetricComparison(
        baseline_value=None,
        candidate_value=None,
        difference=None,
        threshold=0.02,
        status=MetricComparisonStatus.NOT_COMPARABLE,
    )

    assert comparison.status == MetricComparisonStatus.NOT_COMPARABLE


@pytest.mark.parametrize("threshold", [-0.01, float("inf"), float("nan")])
def test_reject_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="Threshold"):
        MetricComparison(
            baseline_value=0.8,
            candidate_value=0.9,
            difference=0.1,
            threshold=threshold,
            status=MetricComparisonStatus.IMPROVED,
        )


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_reject_non_finite_metric_values(value: float) -> None:
    with pytest.raises(ValueError, match="finite numbers"):
        MetricComparison(
            baseline_value=value,
            candidate_value=0.9,
            difference=0.1,
            threshold=0.02,
            status=MetricComparisonStatus.IMPROVED,
        )


def test_reject_inconsistent_difference() -> None:
    with pytest.raises(ValueError, match="Difference"):
        MetricComparison(
            baseline_value=0.8,
            candidate_value=0.9,
            difference=0.2,
            threshold=0.02,
            status=MetricComparisonStatus.IMPROVED,
        )


def test_reject_values_for_non_comparable_metric() -> None:
    with pytest.raises(ValueError, match="Non-comparable"):
        MetricComparison(
            baseline_value=0.8,
            candidate_value=None,
            difference=None,
            threshold=0.02,
            status=MetricComparisonStatus.NOT_COMPARABLE,
        )


def test_reject_missing_values_for_comparable_metric() -> None:
    with pytest.raises(ValueError, match="require all values"):
        MetricComparison(
            baseline_value=0.8,
            candidate_value=None,
            difference=None,
            threshold=0.02,
            status=MetricComparisonStatus.IMPROVED,
        )


@pytest.mark.parametrize(
    ("baseline", "candidate", "threshold", "status"),
    [
        (0.8, 0.9, 0.02, MetricComparisonStatus.IMPROVED),
        (0.9, 0.8, 0.02, MetricComparisonStatus.REGRESSION),
        (0.8, 0.81, 0.02, MetricComparisonStatus.UNCHANGED),
        (0.8, 0.82, 0.02, MetricComparisonStatus.UNCHANGED),
    ],
)
def test_create_metric_with_consistent_status(
    baseline: float,
    candidate: float,
    threshold: float,
    status: MetricComparisonStatus,
) -> None:
    MetricComparison(
        baseline_value=baseline,
        candidate_value=candidate,
        difference=candidate - baseline,
        threshold=threshold,
        status=status,
    )


@pytest.mark.parametrize(
    ("baseline", "candidate", "threshold", "status"),
    [
        (0.8, 0.9, 0.02, MetricComparisonStatus.REGRESSION),
        (0.9, 0.8, 0.02, MetricComparisonStatus.IMPROVED),
        (0.8, 0.81, 0.02, MetricComparisonStatus.IMPROVED),
        (0.8, 0.77, 0.02, MetricComparisonStatus.UNCHANGED),
    ],
)
def test_reject_inconsistent_status(
    baseline: float,
    candidate: float,
    threshold: float,
    status: MetricComparisonStatus,
) -> None:
    with pytest.raises(ValueError, match="Status"):
        MetricComparison(
            baseline_value=baseline,
            candidate_value=candidate,
            difference=candidate - baseline,
            threshold=threshold,
            status=status,
        )
