from uuid import UUID

from knowflow.application.exceptions.evaluation_run_not_found_error import (
    EvaluationRunNotFoundError,
)
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.evaluation_comparison import EvaluationComparison
from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.enums.metric_comparison_status import MetricComparisonStatus
from knowflow.domain.value_objects.evaluation_comparison_summary import (
    EvaluationComparisonSummary,
)
from knowflow.domain.value_objects.evaluation_comparison_thresholds import (
    EvaluationComparisonThresholds,
)
from knowflow.domain.value_objects.metric_comparison import MetricComparison


class CompareEvaluationRuns:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        organization_id: UUID,
        baseline_run_id: UUID,
        candidate_run_id: UUID,
        thresholds: EvaluationComparisonThresholds | None = None,
    ) -> EvaluationComparison:
        if baseline_run_id == candidate_run_id:
            raise ValueError("Cannot compare an evaluation run with itself")

        async with self._uow:
            baseline = await self._uow.evaluation_runs.get_by_id(
                run_id=baseline_run_id,
                organization_id=organization_id,
            )
            candidate = await self._uow.evaluation_runs.get_by_id(
                run_id=candidate_run_id,
                organization_id=organization_id,
            )

            if baseline is None or candidate is None:
                raise EvaluationRunNotFoundError("Evaluation run not found")

            for run in (baseline, candidate):
                if run.organization_id != organization_id:
                    raise EvaluationRunNotFoundError(
                        "Evaluation run does not belong to organization"
                    )

                if run.status not in (
                    EvaluationRunStatus.COMPLETED,
                    EvaluationRunStatus.COMPLETED_WITH_ERRORS,
                ):
                    raise ValueError("Evaluation run is not finalized")

                if run.summary is None:
                    raise ValueError("Evaluation run has no summary")

            if baseline.dataset_id != candidate.dataset_id:
                raise ValueError("Evaluation runs belong to different datasets")

            if baseline.dataset_version_id != candidate.dataset_version_id:
                raise ValueError("Evaluation runs belong to different dataset versions")

            if baseline.mode != candidate.mode:
                raise ValueError("Evaluation runs have different modes")

            comparison_thresholds = thresholds or EvaluationComparisonThresholds()

            metrics: dict[str, MetricComparison] = {}
            baseline_summary = baseline.summary
            candidate_summary = candidate.summary

            if baseline_summary is None or candidate_summary is None:
                raise ValueError("Evaluation run has no summary")

            if baseline.mode in (
                EvaluationRunMode.FULL,
                EvaluationRunMode.RETRIEVAL_ONLY,
            ):
                baseline_retrieval = baseline_summary.retrieval_metrics
                candidate_retrieval = candidate_summary.retrieval_metrics

                metrics.update(
                    {
                        "recall": self._compare_metric(
                            baseline_retrieval.recall if baseline_retrieval else None,
                            candidate_retrieval.recall if candidate_retrieval else None,
                            comparison_thresholds.recall,
                        ),
                        "precision": self._compare_metric(
                            baseline_retrieval.precision
                            if baseline_retrieval
                            else None,
                            candidate_retrieval.precision
                            if candidate_retrieval
                            else None,
                            comparison_thresholds.precision,
                        ),
                        "mrr": self._compare_metric(
                            baseline_retrieval.mrr if baseline_retrieval else None,
                            candidate_retrieval.mrr if candidate_retrieval else None,
                            comparison_thresholds.mrr,
                        ),
                        "ndcg": self._compare_metric(
                            baseline_retrieval.ndcg if baseline_retrieval else None,
                            candidate_retrieval.ndcg if candidate_retrieval else None,
                            comparison_thresholds.ndcg,
                        ),
                    }
                )

            if baseline.mode in (
                EvaluationRunMode.FULL,
                EvaluationRunMode.ANSWER_ONLY,
            ):
                baseline_answer = baseline_summary.answer_metrics
                candidate_answer = candidate_summary.answer_metrics

                metrics.update(
                    {
                        "faithfulness": self._compare_metric(
                            baseline_answer.faithfulness if baseline_answer else None,
                            candidate_answer.faithfulness if candidate_answer else None,
                            comparison_thresholds.faithfulness,
                        ),
                        "answer_relevancy": self._compare_metric(
                            baseline_answer.answer_relevancy
                            if baseline_answer
                            else None,
                            candidate_answer.answer_relevancy
                            if candidate_answer
                            else None,
                            comparison_thresholds.answer_relevancy,
                        ),
                        "citation_accuracy": self._compare_metric(
                            baseline_answer.citation_accuracy
                            if baseline_answer
                            else None,
                            candidate_answer.citation_accuracy
                            if candidate_answer
                            else None,
                            comparison_thresholds.citation_accuracy,
                        ),
                    }
                )

            summary = self._build_summary(metrics)

            comparison = EvaluationComparison(
                organization_id=organization_id,
                baseline_run_id=baseline.id,
                candidate_run_id=candidate.id,
                thresholds=comparison_thresholds,
                metrics=metrics,
                summary=summary,
            )

            await self._uow.evaluation_comparisons.add(comparison)
            await self._uow.commit()

            return comparison

    @staticmethod
    def _compare_metric(
        baseline_value: float | None,
        candidate_value: float | None,
        threshold: float,
    ) -> MetricComparison:
        if baseline_value is None or candidate_value is None:
            return MetricComparison(
                baseline_value=None,
                candidate_value=None,
                difference=None,
                threshold=threshold,
                status=MetricComparisonStatus.NOT_COMPARABLE,
            )

        difference = candidate_value - baseline_value

        if difference < -threshold:
            status = MetricComparisonStatus.REGRESSION
        elif difference > threshold:
            status = MetricComparisonStatus.IMPROVED
        else:
            status = MetricComparisonStatus.UNCHANGED

        return MetricComparison(
            baseline_value=baseline_value,
            candidate_value=candidate_value,
            difference=difference,
            threshold=threshold,
            status=status,
        )

    @staticmethod
    def _build_summary(
        metrics: dict[str, MetricComparison],
    ) -> EvaluationComparisonSummary:
        statuses = [metric.status for metric in metrics.values()]

        improved = statuses.count(MetricComparisonStatus.IMPROVED)
        regressed = statuses.count(MetricComparisonStatus.REGRESSION)
        unchanged = statuses.count(MetricComparisonStatus.UNCHANGED)
        not_comparable = statuses.count(MetricComparisonStatus.NOT_COMPARABLE)

        comparable = improved + regressed + unchanged

        if regressed:
            status = EvaluationComparisonStatus.REGRESSION_DETECTED
        elif not_comparable:
            status = EvaluationComparisonStatus.PARTIALLY_COMPARABLE
        elif improved:
            status = EvaluationComparisonStatus.IMPROVED
        else:
            status = EvaluationComparisonStatus.UNCHANGED

        return EvaluationComparisonSummary(
            total_metrics=len(metrics),
            comparable_metrics=comparable,
            improved_metrics=improved,
            regressed_metrics=regressed,
            unchanged_metrics=unchanged,
            not_comparable_metrics=not_comparable,
            status=status,
        )
