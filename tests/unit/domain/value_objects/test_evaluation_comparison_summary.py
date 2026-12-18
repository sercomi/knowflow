import pytest

from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)


def test_create_improved_summary() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=3,
        comparable_metrics=3,
        improved_metrics=2,
        regressed_metrics=0,
        unchanged_metrics=1,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.IMPROVED,
    )

    assert summary.improved_metrics == 2


def test_create_regression_summary() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=3,
        comparable_metrics=3,
        improved_metrics=1,
        regressed_metrics=1,
        unchanged_metrics=1,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.REGRESSION_DETECTED,
    )

    assert summary.status == EvaluationComparisonStatus.REGRESSION_DETECTED


def test_create_partially_comparable_summary() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=3,
        comparable_metrics=2,
        improved_metrics=1,
        regressed_metrics=0,
        unchanged_metrics=1,
        not_comparable_metrics=1,
        status=EvaluationComparisonStatus.PARTIALLY_COMPARABLE,
    )

    assert summary.not_comparable_metrics == 1


def test_create_unchanged_summary() -> None:
    summary = EvaluationComparisonSummary(
        total_metrics=2,
        comparable_metrics=2,
        improved_metrics=0,
        regressed_metrics=0,
        unchanged_metrics=2,
        not_comparable_metrics=0,
        status=EvaluationComparisonStatus.UNCHANGED,
    )

    assert summary.status == EvaluationComparisonStatus.UNCHANGED


@pytest.mark.parametrize(
    "field",
    [
        "total_metrics",
        "comparable_metrics",
        "improved_metrics",
        "regressed_metrics",
        "unchanged_metrics",
        "not_comparable_metrics",
    ],
)
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_reject_invalid_counts(field: str, value: int | float | bool) -> None:
    values = {
        "total_metrics": 2,
        "comparable_metrics": 2,
        "improved_metrics": 0,
        "regressed_metrics": 0,
        "unchanged_metrics": 2,
        "not_comparable_metrics": 0,
        "status": EvaluationComparisonStatus.UNCHANGED,
    }
    values[field] = value

    with pytest.raises(ValueError, match="non-negative integers"):
        EvaluationComparisonSummary(**values)


def test_reject_empty_summary() -> None:
    with pytest.raises(ValueError, match="at least one metric"):
        EvaluationComparisonSummary(
            total_metrics=0,
            comparable_metrics=0,
            improved_metrics=0,
            regressed_metrics=0,
            unchanged_metrics=0,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.UNCHANGED,
        )


def test_reject_inconsistent_comparable_counts() -> None:
    with pytest.raises(ValueError, match="must match total"):
        EvaluationComparisonSummary(
            total_metrics=3,
            comparable_metrics=1,
            improved_metrics=1,
            regressed_metrics=0,
            unchanged_metrics=1,
            not_comparable_metrics=1,
            status=EvaluationComparisonStatus.PARTIALLY_COMPARABLE,
        )


def test_reject_inconsistent_metric_status_counts() -> None:
    with pytest.raises(ValueError, match="comparable metric count"):
        EvaluationComparisonSummary(
            total_metrics=2,
            comparable_metrics=2,
            improved_metrics=1,
            regressed_metrics=0,
            unchanged_metrics=0,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.IMPROVED,
        )


def test_reject_status_without_regression_priority() -> None:
    with pytest.raises(ValueError, match="does not match"):
        EvaluationComparisonSummary(
            total_metrics=2,
            comparable_metrics=2,
            improved_metrics=1,
            regressed_metrics=1,
            unchanged_metrics=0,
            not_comparable_metrics=0,
            status=EvaluationComparisonStatus.IMPROVED,
        )


def test_reject_invalid_status() -> None:
    with pytest.raises(ValueError, match="Invalid evaluation comparison status"):
        EvaluationComparisonSummary(
            total_metrics=1,
            comparable_metrics=1,
            improved_metrics=0,
            regressed_metrics=0,
            unchanged_metrics=1,
            not_comparable_metrics=0,
            status="unchanged",  # type: ignore[arg-type]
        )
