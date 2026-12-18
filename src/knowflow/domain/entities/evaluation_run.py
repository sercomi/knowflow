from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.evaluation_run_summary import (
    EvaluationRunSummary,
)
from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    organization_id: UUID
    dataset_id: UUID
    dataset_version_id: UUID
    mode: EvaluationRunMode
    config: EvaluationRunConfig
    expected_case_ids: frozenset[UUID]
    id: UUID = field(default_factory=generate_id)
    status: EvaluationRunStatus = EvaluationRunStatus.RUNNING
    results: tuple[EvaluationRunCaseResult, ...] = ()
    summary: EvaluationRunSummary | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None

    def __post_init__(self) -> None:
        expected_case_ids = frozenset(self.expected_case_ids)

        if not expected_case_ids:
            raise ValueError("Evaluation run must contain at least one case")

        if not all(isinstance(case_id, UUID) for case_id in expected_case_ids):
            raise ValueError("Expected case IDs must be UUIDs")

        object.__setattr__(self, "expected_case_ids", expected_case_ids)

        if not isinstance(self.results, tuple):
            object.__setattr__(self, "results", tuple(self.results))

        if not isinstance(self.mode, EvaluationRunMode):
            raise ValueError("Invalid evaluation run mode")

        if not isinstance(self.status, EvaluationRunStatus):
            raise ValueError("Invalid evaluation run status")

        if not isinstance(self.config, EvaluationRunConfig):
            raise ValueError("Invalid evaluation run configuration")

        if not all(
            isinstance(result, EvaluationRunCaseResult) for result in self.results
        ):
            raise ValueError("All results must be EvaluationRunCaseResult instances")

        result_case_ids = [result.evaluation_case_id for result in self.results]

        if len(result_case_ids) != len(set(result_case_ids)):
            raise ValueError("Evaluation run cannot contain duplicate case results")

        if not set(result_case_ids).issubset(expected_case_ids):
            raise ValueError("Result contains an unexpected evaluation case")

        for result in self.results:
            if (
                self.mode == EvaluationRunMode.RETRIEVAL_ONLY
                and result.answer_metrics is not None
            ):
                raise ValueError("Retrieval-only runs cannot contain answer metrics")

            if (
                self.mode == EvaluationRunMode.ANSWER_ONLY
                and result.retrieval_metrics is not None
            ):
                raise ValueError("Answer-only runs cannot contain retrieval metrics")

            if result.status != EvaluationRunCaseStatus.SUCCESS:
                continue

            if self.mode == EvaluationRunMode.FULL and (
                result.retrieval_metrics is None or result.answer_metrics is None
            ):
                raise ValueError("Full runs require retrieval and answer metrics")

            if (
                self.mode == EvaluationRunMode.RETRIEVAL_ONLY
                and result.retrieval_metrics is None
            ):
                raise ValueError("Retrieval-only runs require retrieval metrics")

            if (
                self.mode == EvaluationRunMode.ANSWER_ONLY
                and result.answer_metrics is None
            ):
                raise ValueError("Answer-only runs require answer metrics")

        if self.status == EvaluationRunStatus.RUNNING:
            if self.completed_at is not None or self.summary is not None:
                raise ValueError(
                    "Running evaluation run cannot have completion metadata"
                )

            if len(self.results) == len(expected_case_ids):
                raise ValueError("Completed results require a finalized evaluation run")

        elif self.status in (
            EvaluationRunStatus.COMPLETED,
            EvaluationRunStatus.COMPLETED_WITH_ERRORS,
        ):
            if len(self.results) != len(expected_case_ids):
                raise ValueError(
                    "Completed evaluation run must contain all case results"
                )

            if self.completed_at is None or self.summary is None:
                raise ValueError(
                    "Completed evaluation run requires completion metadata"
                )

            has_errors = any(
                result.status == EvaluationRunCaseStatus.ERROR
                for result in self.results
            )

            expected_status = (
                EvaluationRunStatus.COMPLETED_WITH_ERRORS
                if has_errors
                else EvaluationRunStatus.COMPLETED
            )

            if self.status != expected_status:
                raise ValueError("Evaluation run status does not match its results")

            if self.summary.total_cases != len(self.results):
                raise ValueError("Summary total cases do not match results")

            successful_count = sum(
                result.status == EvaluationRunCaseStatus.SUCCESS
                for result in self.results
            )
            failed_count = sum(
                result.status == EvaluationRunCaseStatus.ERROR
                for result in self.results
            )

            if (
                self.summary.successful_cases != successful_count
                or self.summary.failed_cases != failed_count
            ):
                raise ValueError("Summary case counts do not match results")

            retrieval_count = sum(
                result.retrieval_metrics is not None for result in self.results
            )
            answer_count = sum(
                result.answer_metrics is not None for result in self.results
            )

            if (
                self.summary.retrieval_case_count != retrieval_count
                or self.summary.answer_case_count != answer_count
            ):
                raise ValueError("Summary metric counts do not match results")

        elif self.status in (
            EvaluationRunStatus.FAILED,
            EvaluationRunStatus.CANCELLED,
        ):
            if self.completed_at is None:
                raise ValueError(
                    "Failed or cancelled evaluation run requires a completion date"
                )

            if self.summary is not None:
                raise ValueError(
                    "Failed or cancelled evaluation run cannot have a summary"
                )
        else:
            raise ValueError("Invalid evaluation run status")

    def add_result(self, result: EvaluationRunCaseResult) -> EvaluationRun:
        if not isinstance(result, EvaluationRunCaseResult):
            raise ValueError("Invalid evaluation run case result")

        if self.status != EvaluationRunStatus.RUNNING:
            raise ValueError("Cannot add results to a finalized evaluation run")

        if result.evaluation_case_id not in self.expected_case_ids:
            raise ValueError("Result does not belong to this evaluation run")

        if any(
            existing.evaluation_case_id == result.evaluation_case_id
            for existing in self.results
        ):
            raise ValueError("Evaluation case already has a result")

        updated_results = (*self.results, result)

        if len(updated_results) < len(self.expected_case_ids):
            return replace(self, results=updated_results)

        successful_results = tuple(
            item
            for item in updated_results
            if item.status == EvaluationRunCaseStatus.SUCCESS
        )
        failed_results = tuple(
            item
            for item in updated_results
            if item.status == EvaluationRunCaseStatus.ERROR
        )

        retrieval_results = tuple(
            item.retrieval_metrics
            for item in updated_results
            if item.retrieval_metrics is not None
        )
        answer_results = tuple(
            item.answer_metrics
            for item in updated_results
            if item.answer_metrics is not None
        )

        retrieval_summary = None
        if retrieval_results:
            retrieval_summary = RetrievalMetrics(
                recall=sum(item.recall for item in retrieval_results)
                / len(retrieval_results),
                precision=sum(item.precision for item in retrieval_results)
                / len(retrieval_results),
                mrr=sum(item.mrr for item in retrieval_results)
                / len(retrieval_results),
                ndcg=sum(item.ndcg for item in retrieval_results)
                / len(retrieval_results),
            )

        answer_summary = None
        if answer_results:
            answer_summary = AnswerMetrics(
                faithfulness=sum(item.faithfulness for item in answer_results)
                / len(answer_results),
                answer_relevancy=sum(item.answer_relevancy for item in answer_results)
                / len(answer_results),
                citation_accuracy=sum(item.citation_accuracy for item in answer_results)
                / len(answer_results),
            )

        summary = EvaluationRunSummary(
            total_cases=len(updated_results),
            successful_cases=len(successful_results),
            failed_cases=len(failed_results),
            retrieval_case_count=len(retrieval_results),
            answer_case_count=len(answer_results),
            retrieval_metrics=retrieval_summary,
            answer_metrics=answer_summary,
        )

        final_status = (
            EvaluationRunStatus.COMPLETED
            if not failed_results
            else EvaluationRunStatus.COMPLETED_WITH_ERRORS
        )

        return replace(
            self,
            results=updated_results,
            status=final_status,
            summary=summary,
            completed_at=datetime.now(UTC),
        )

    def fail(self) -> EvaluationRun:
        if self.status != EvaluationRunStatus.RUNNING:
            raise ValueError("Only running evaluation runs can be failed")

        return replace(
            self,
            status=EvaluationRunStatus.FAILED,
            completed_at=datetime.now(UTC),
        )

    def cancel(self) -> EvaluationRun:
        if self.status != EvaluationRunStatus.RUNNING:
            raise ValueError("Only running evaluation runs can be cancelled")

        return replace(
            self,
            status=EvaluationRunStatus.CANCELLED,
            completed_at=datetime.now(UTC),
        )
