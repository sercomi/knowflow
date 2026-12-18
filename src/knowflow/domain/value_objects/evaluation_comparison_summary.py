from dataclasses import dataclass

from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)


@dataclass(frozen=True, slots=True)
class EvaluationComparisonSummary:
    total_metrics: int
    comparable_metrics: int
    improved_metrics: int
    regressed_metrics: int
    unchanged_metrics: int
    not_comparable_metrics: int
    status: EvaluationComparisonStatus

    def __post_init__(self) -> None:
        counts = (
            self.total_metrics,
            self.comparable_metrics,
            self.improved_metrics,
            self.regressed_metrics,
            self.unchanged_metrics,
            self.not_comparable_metrics,
        )

        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts
        ):
            raise ValueError("Summary counts must be non-negative integers")

        if self.total_metrics == 0:
            raise ValueError("Summary must contain at least one metric")

        if self.comparable_metrics + self.not_comparable_metrics != self.total_metrics:
            raise ValueError("Comparable and non-comparable metrics must match total")

        if (
            self.improved_metrics + self.regressed_metrics + self.unchanged_metrics
            != self.comparable_metrics
        ):
            raise ValueError("Metric statuses must match comparable metric count")

        if not isinstance(self.status, EvaluationComparisonStatus):
            raise ValueError("Invalid evaluation comparison status")

        if self.regressed_metrics > 0:
            expected_status = EvaluationComparisonStatus.REGRESSION_DETECTED
        elif self.not_comparable_metrics > 0:
            expected_status = EvaluationComparisonStatus.PARTIALLY_COMPARABLE
        elif self.improved_metrics > 0:
            expected_status = EvaluationComparisonStatus.IMPROVED
        else:
            expected_status = EvaluationComparisonStatus.UNCHANGED

        if self.status != expected_status:
            raise ValueError("Summary status does not match metric results")
