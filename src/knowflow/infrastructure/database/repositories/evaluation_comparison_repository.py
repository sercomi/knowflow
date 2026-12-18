from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.application.ports.evaluation_comparison_repository import (
    EvaluationComparisonRepository,
)
from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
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
from knowflow.domain.value_objects.metric_comparison import MetricComparison
from knowflow.infrastructure.database.models import EvaluationComparisonModel


class SqlAlchemyEvaluationComparisonRepository(EvaluationComparisonRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, comparison: EvaluationComparison) -> None:
        model = EvaluationComparisonModel(
            id=comparison.id,
            organization_id=comparison.organization_id,
            baseline_run_id=comparison.baseline_run_id,
            candidate_run_id=comparison.candidate_run_id,
            thresholds=self._thresholds_to_dict(comparison.thresholds),
            metrics=self._metrics_to_dict(comparison.metrics),
            summary=self._summary_to_dict(comparison.summary),
            status=comparison.summary.status.value,
            created_at=comparison.created_at,
        )

        self._session.add(model)

    async def get_by_id(
        self,
        comparison_id: UUID,
        organization_id: UUID,
    ) -> EvaluationComparison | None:
        statement = select(EvaluationComparisonModel).where(
            EvaluationComparisonModel.id == comparison_id,
            EvaluationComparisonModel.organization_id == organization_id,
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    @staticmethod
    def _to_domain(model: EvaluationComparisonModel) -> EvaluationComparison:
        thresholds = EvaluationComparisonThresholds(**model.thresholds)

        metrics = {
            name: MetricComparison(
                baseline_value=metric["baseline_value"],
                candidate_value=metric["candidate_value"],
                difference=metric["difference"],
                threshold=metric["threshold"],
                status=MetricComparisonStatus(metric["status"]),
            )
            for name, metric in model.metrics.items()
        }

        summary = EvaluationComparisonSummary(
            total_metrics=model.summary["total_metrics"],
            comparable_metrics=model.summary["comparable_metrics"],
            improved_metrics=model.summary["improved_metrics"],
            regressed_metrics=model.summary["regressed_metrics"],
            unchanged_metrics=model.summary["unchanged_metrics"],
            not_comparable_metrics=model.summary["not_comparable_metrics"],
            status=EvaluationComparisonStatus(model.summary["status"]),
        )

        return EvaluationComparison(
            id=model.id,
            organization_id=model.organization_id,
            baseline_run_id=model.baseline_run_id,
            candidate_run_id=model.candidate_run_id,
            thresholds=thresholds,
            metrics=metrics,
            summary=summary,
            created_at=model.created_at,
        )

    @staticmethod
    def _thresholds_to_dict(
        thresholds: EvaluationComparisonThresholds,
    ) -> dict[str, float]:
        return {
            "recall": thresholds.recall,
            "precision": thresholds.precision,
            "mrr": thresholds.mrr,
            "ndcg": thresholds.ndcg,
            "faithfulness": thresholds.faithfulness,
            "answer_relevancy": thresholds.answer_relevancy,
            "citation_accuracy": thresholds.citation_accuracy,
        }

    @staticmethod
    def _metrics_to_dict(
        metrics: dict[str, MetricComparison] | Any,
    ) -> dict[str, dict[str, float | str | None]]:
        return {
            name: {
                "baseline_value": metric.baseline_value,
                "candidate_value": metric.candidate_value,
                "difference": metric.difference,
                "threshold": metric.threshold,
                "status": metric.status.value,
            }
            for name, metric in metrics.items()
        }

    @staticmethod
    def _summary_to_dict(
        summary: EvaluationComparisonSummary,
    ) -> dict[str, int | str]:
        return {
            "total_metrics": summary.total_metrics,
            "comparable_metrics": summary.comparable_metrics,
            "improved_metrics": summary.improved_metrics,
            "regressed_metrics": summary.regressed_metrics,
            "unchanged_metrics": summary.unchanged_metrics,
            "not_comparable_metrics": summary.not_comparable_metrics,
            "status": summary.status.value,
        }
