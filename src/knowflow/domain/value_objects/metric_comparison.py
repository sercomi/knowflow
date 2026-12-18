from dataclasses import dataclass
from math import isclose, isfinite

from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)


@dataclass(frozen=True, slots=True)
class MetricComparison:
    baseline_value: float | None
    candidate_value: float | None
    difference: float | None
    threshold: float
    status: MetricComparisonStatus

    def __post_init__(self) -> None:
        if not isinstance(self.status, MetricComparisonStatus):
            raise ValueError("Invalid metric comparison status")

        if (
            not isinstance(self.threshold, (int, float))
            or isinstance(self.threshold, bool)
            or not isfinite(self.threshold)
            or self.threshold < 0
        ):
            raise ValueError("Threshold must be a non-negative finite number")

        values = (
            self.baseline_value,
            self.candidate_value,
            self.difference,
        )

        for value in values:
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not isfinite(value)
            ):
                raise ValueError("Metric values must be finite numbers or None")

        if self.status == MetricComparisonStatus.NOT_COMPARABLE:
            if any(value is not None for value in values):
                raise ValueError("Non-comparable metrics cannot contain values")
            return

        if (
            self.baseline_value is None
            or self.candidate_value is None
            or self.difference is None
        ):
            raise ValueError("Comparable metrics require all values")

        if not isclose(
            self.difference,
            self.candidate_value - self.baseline_value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("Difference does not match metric values")

        if self.difference < -self.threshold:
            expected_status = MetricComparisonStatus.REGRESSION
        elif self.difference > self.threshold:
            expected_status = MetricComparisonStatus.IMPROVED
        else:
            expected_status = MetricComparisonStatus.UNCHANGED

        if self.status != expected_status:
            raise ValueError("Status does not match metric difference and threshold")
