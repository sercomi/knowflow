from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.evaluation_run_summary import (
    EvaluationRunSummary,
)
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics
from knowflow.infrastructure.database.models import (
    EvaluationRunCaseModel,
    EvaluationRunCaseResultModel,
    EvaluationRunModel,
)


class SqlAlchemyEvaluationRunRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        run_id: UUID,
        organization_id: UUID,
    ) -> EvaluationRun | None:
        statement = (
            select(EvaluationRunModel)
            .where(
                EvaluationRunModel.id == run_id,
                EvaluationRunModel.organization_id == organization_id,
            )
            .options(
                selectinload(EvaluationRunModel.cases).selectinload(
                    EvaluationRunCaseModel.result
                )
            )
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    async def add(self, run: EvaluationRun) -> None:
        results_by_case_id = {
            result.evaluation_case_id: result for result in run.results
        }

        cases = []

        for case_id in sorted(run.expected_case_ids):
            case_model = EvaluationRunCaseModel(
                evaluation_run_id=run.id,
                evaluation_case_id=case_id,
                organization_id=run.organization_id,
                dataset_version_id=run.dataset_version_id,
            )

            case_result = results_by_case_id.get(case_id)

            if case_result is not None:
                case_model.result = self._result_to_model(run, case_result)

            cases.append(case_model)

        model = EvaluationRunModel(
            id=run.id,
            organization_id=run.organization_id,
            dataset_id=run.dataset_id,
            dataset_version_id=run.dataset_version_id,
            mode=run.mode.value,
            status=run.status.value,
            config_snapshot=self._to_json_value(run.config.snapshot),
            summary=(
                self._summary_to_dict(run.summary) if run.summary is not None else None
            ),
            created_at=run.created_at,
            completed_at=run.completed_at,
            cases=cases,
        )

        self._session.add(model)

    async def update(self, run: EvaluationRun) -> None:
        statement = (
            select(EvaluationRunModel)
            .where(
                EvaluationRunModel.id == run.id,
                EvaluationRunModel.organization_id == run.organization_id,
            )
            .options(
                selectinload(EvaluationRunModel.cases).selectinload(
                    EvaluationRunCaseModel.result
                )
            )
            .with_for_update()
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        if model is None:
            raise EntityNotFoundError("Evaluation run not found")

        if (
            model.dataset_id != run.dataset_id
            or model.dataset_version_id != run.dataset_version_id
            or model.mode != run.mode.value
            or model.config_snapshot != self._to_json_value(run.config.snapshot)
            or model.created_at != run.created_at
        ):
            raise ValueError("Evaluation run metadata cannot be modified")

        existing_case_ids = {case.evaluation_case_id for case in model.cases}

        if existing_case_ids != run.expected_case_ids:
            raise ValueError("Expected evaluation cases cannot be modified")

        existing_results = {
            case.evaluation_case_id: case.result
            for case in model.cases
            if case.result is not None
        }

        incoming_results = {item.evaluation_case_id: item for item in run.results}
        if not incoming_results.keys() <= run.expected_case_ids:
            raise ValueError("Evaluation results contain unexpected cases")

        if not existing_results.keys() <= incoming_results.keys():
            raise ValueError("Existing evaluation results cannot be removed")

        for case_id, existing in existing_results.items():
            incoming = incoming_results[case_id]

            if (
                existing.status != incoming.status.value
                or existing.retrieval_metrics
                != (
                    self._retrieval_metrics_to_dict(incoming.retrieval_metrics)
                    if incoming.retrieval_metrics is not None
                    else None
                )
                or existing.answer_metrics
                != (
                    self._answer_metrics_to_dict(incoming.answer_metrics)
                    if incoming.answer_metrics is not None
                    else None
                )
                or existing.error_type != incoming.error_type
            ):
                raise ValueError("Existing evaluation results cannot be modified")

        if model.status != EvaluationRunStatus.RUNNING.value:
            raise ValueError("Finalized evaluation runs cannot be modified")

        cases_by_id = {case.evaluation_case_id: case for case in model.cases}

        for case_id, incoming in incoming_results.items():
            if case_id in existing_results:
                continue

            case_model = cases_by_id[case_id]
            case_model.result = self._result_to_model(run, incoming)

        model.status = run.status.value
        model.summary = (
            self._summary_to_dict(run.summary) if run.summary is not None else None
        )
        model.completed_at = run.completed_at

    @staticmethod
    def _to_domain(model: EvaluationRunModel) -> EvaluationRun:
        results = tuple(
            EvaluationRunCaseResult(
                evaluation_case_id=case.evaluation_case_id,
                status=EvaluationRunCaseStatus(case.result.status),
                retrieval_metrics=(
                    RetrievalMetrics(**case.result.retrieval_metrics)
                    if case.result.retrieval_metrics is not None
                    else None
                ),
                answer_metrics=(
                    AnswerMetrics(**case.result.answer_metrics)
                    if case.result.answer_metrics is not None
                    else None
                ),
                error_type=case.result.error_type,
            )
            for case in sorted(
                model.cases,
                key=lambda item: item.evaluation_case_id,
            )
            if case.result is not None
        )

        summary = (
            EvaluationRunSummary(
                total_cases=model.summary["total_cases"],
                successful_cases=model.summary["successful_cases"],
                failed_cases=model.summary["failed_cases"],
                retrieval_case_count=model.summary["retrieval_case_count"],
                answer_case_count=model.summary["answer_case_count"],
                retrieval_metrics=(
                    RetrievalMetrics(**model.summary["retrieval_metrics"])
                    if model.summary["retrieval_metrics"] is not None
                    else None
                ),
                answer_metrics=(
                    AnswerMetrics(**model.summary["answer_metrics"])
                    if model.summary["answer_metrics"] is not None
                    else None
                ),
            )
            if model.summary is not None
            else None
        )

        return EvaluationRun(
            id=model.id,
            organization_id=model.organization_id,
            dataset_id=model.dataset_id,
            dataset_version_id=model.dataset_version_id,
            mode=EvaluationRunMode(model.mode),
            config=EvaluationRunConfig(model.config_snapshot),
            expected_case_ids=frozenset(
                case.evaluation_case_id for case in model.cases
            ),
            status=EvaluationRunStatus(model.status),
            results=results,
            summary=summary,
            created_at=model.created_at,
            completed_at=model.completed_at,
        )

    @staticmethod
    def _retrieval_metrics_to_dict(
        metrics: RetrievalMetrics,
    ) -> dict[str, float]:
        return {
            "recall": metrics.recall,
            "precision": metrics.precision,
            "mrr": metrics.mrr,
            "ndcg": metrics.ndcg,
        }

    @staticmethod
    def _answer_metrics_to_dict(
        metrics: AnswerMetrics,
    ) -> dict[str, float]:
        return {
            "faithfulness": metrics.faithfulness,
            "answer_relevancy": metrics.answer_relevancy,
            "citation_accuracy": metrics.citation_accuracy,
        }

    @classmethod
    def _summary_to_dict(
        cls,
        summary: EvaluationRunSummary,
    ) -> dict[str, Any]:
        return {
            "total_cases": summary.total_cases,
            "successful_cases": summary.successful_cases,
            "failed_cases": summary.failed_cases,
            "retrieval_case_count": summary.retrieval_case_count,
            "answer_case_count": summary.answer_case_count,
            "retrieval_metrics": (
                cls._retrieval_metrics_to_dict(summary.retrieval_metrics)
                if summary.retrieval_metrics is not None
                else None
            ),
            "answer_metrics": (
                cls._answer_metrics_to_dict(summary.answer_metrics)
                if summary.answer_metrics is not None
                else None
            ),
        }

    @staticmethod
    def _to_json_value(value: Any) -> Any:
        if isinstance(value, dict) or hasattr(value, "items"):
            return {
                key: SqlAlchemyEvaluationRunRepository._to_json_value(item)
                for key, item in value.items()
            }

        if isinstance(value, (tuple, list)):
            return [
                SqlAlchemyEvaluationRunRepository._to_json_value(item) for item in value
            ]

        return value

    @classmethod
    def _result_to_model(
        cls,
        run: EvaluationRun,
        result: EvaluationRunCaseResult,
    ) -> EvaluationRunCaseResultModel:
        return EvaluationRunCaseResultModel(
            evaluation_run_id=run.id,
            evaluation_case_id=result.evaluation_case_id,
            organization_id=run.organization_id,
            dataset_version_id=run.dataset_version_id,
            status=result.status.value,
            retrieval_metrics=(
                cls._retrieval_metrics_to_dict(result.retrieval_metrics)
                if result.retrieval_metrics is not None
                else None
            ),
            answer_metrics=(
                cls._answer_metrics_to_dict(result.answer_metrics)
                if result.answer_metrics is not None
                else None
            ),
            error_type=result.error_type,
        )
