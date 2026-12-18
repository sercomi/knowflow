from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isclose
from types import MappingProxyType
from uuid import UUID

from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.metric_comparison_status import MetricComparisonStatus
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.domain.value_objects.metric_comparison import MetricComparison


@dataclass(frozen=True, slots=True)
class EvaluationComparison:
    organization_id: UUID
    baseline_run_id: UUID
    candidate_run_id: UUID
    thresholds: EvaluationComparisonThresholds
    metrics: Mapping[str, MetricComparison]
    summary: EvaluationComparisonSummary
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.baseline_run_id == self.candidate_run_id:
            raise ValueError("Cannot compare an evaluation run with itself")

        if not isinstance(self.thresholds, EvaluationComparisonThresholds):
            raise ValueError("Invalid evaluation comparison thresholds")

        if not self.metrics:
            raise ValueError("Evaluation comparison must contain metrics")

        if not all(
            isinstance(name, str) and name and isinstance(metric, MetricComparison)
            for name, metric in self.metrics.items()
        ):
            raise ValueError("Invalid metric comparison entries")

        if not isinstance(self.summary, EvaluationComparisonSummary):
            raise ValueError("Invalid evaluation comparison summary")

        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(self.metrics)),
        )

        for name, metric in self.metrics.items():
            expected_threshold = getattr(self.thresholds, name, None)

            if expected_threshold is None:
                raise ValueError(f"Unknown metric name: {name}")

            if not isclose(
                metric.threshold,
                expected_threshold,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Threshold for metric '{name}' does not match configured threshold"
                )

        if len(self.metrics) != self.summary.total_metrics:
            raise ValueError("Summary total metrics do not match comparison metrics")

        if (
            sum(
                metric.status == MetricComparisonStatus.NOT_COMPARABLE
                for metric in self.metrics.values()
            )
            != self.summary.not_comparable_metrics
        ):
            raise ValueError("Summary not-comparable count does not match metrics")

        if (
            sum(
                metric.status == MetricComparisonStatus.IMPROVED
                for metric in self.metrics.values()
            )
            != self.summary.improved_metrics
        ):
            raise ValueError("Summary improved count does not match metrics")

        if (
            sum(
                metric.status == MetricComparisonStatus.REGRESSION
                for metric in self.metrics.values()
            )
            != self.summary.regressed_metrics
        ):
            raise ValueError("Summary regression count does not match metrics")

        if (
            sum(
                metric.status == MetricComparisonStatus.UNCHANGED
                for metric in self.metrics.values()
            )
            != self.summary.unchanged_metrics
        ):
            raise ValueError("Summary unchanged count does not match metrics")

        comparable_count = sum(
            metric.status != MetricComparisonStatus.NOT_COMPARABLE
            for metric in self.metrics.values()
        )

        if comparable_count != self.summary.comparable_metrics:
            raise ValueError("Summary comparable count does not match metrics")

        if self.summary.regressed_metrics > 0:
            expected_status = EvaluationComparisonStatus.REGRESSION_DETECTED
        elif self.summary.not_comparable_metrics > 0:
            expected_status = EvaluationComparisonStatus.PARTIALLY_COMPARABLE
        elif self.summary.improved_metrics > 0:
            expected_status = EvaluationComparisonStatus.IMPROVED
        else:
            expected_status = EvaluationComparisonStatus.UNCHANGED

        if self.summary.status != expected_status:
            raise ValueError("Comparison status does not match summary")
