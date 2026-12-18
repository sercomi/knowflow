import asyncio
import logging
from contextlib import suppress
from uuid import UUID

from knowflow.application.exceptions.evaluation_dataset_not_found_error import (
    EvaluationDatasetNotFoundError,
)
from knowflow.application.ports.evaluation_pipeline_executor import (
    EvaluationPipelineExecutor,
)
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.evaluation_run import EvaluationRun
from knowflow.domain.entities.evaluation_run_case_result import (
    EvaluationRunCaseResult,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)

logger = logging.getLogger(__name__)


class ExecuteEvaluationRun:
    def __init__(
        self,
        uow: UnitOfWork,
        pipeline_executor: EvaluationPipelineExecutor,
    ) -> None:
        self._uow = uow
        self._pipeline_executor = pipeline_executor

    async def execute(
        self,
        *,
        organization_id: UUID,
        dataset_id: UUID,
        mode: EvaluationRunMode,
        config: EvaluationRunConfig,
    ) -> EvaluationRun:
        async with self._uow:
            dataset = await self._uow.evaluation_datasets.get_by_id(
                dataset_id=dataset_id,
                organization_id=organization_id,
            )

            if dataset is None:
                raise EvaluationDatasetNotFoundError("Evaluation dataset not found")

            if dataset.organization_id != organization_id:
                raise EvaluationDatasetNotFoundError(
                    "Evaluation dataset does not belong to organization"
                )

            version = dataset.latest_published_version

            if version is None:
                raise ValueError("Evaluation dataset has no published version")

            if not version.cases:
                raise ValueError("Published evaluation dataset version has no cases")

            run = EvaluationRun(
                organization_id=organization_id,
                dataset_id=dataset.id,
                dataset_version_id=version.id,
                mode=mode,
                config=config,
                expected_case_ids=frozenset(case.id for case in version.cases),
            )

            try:
                await self._uow.evaluation_runs.add(run)
                await self._uow.commit()

                for case in version.cases:
                    try:
                        pipeline_result = await self._pipeline_executor.execute(
                            organization_id=organization_id,
                            case=case,
                            mode=mode,
                            config=config,
                        )

                        retrieval_metrics = pipeline_result.retrieval_metrics
                        answer_metrics = pipeline_result.answer_metrics

                        if mode == EvaluationRunMode.FULL:
                            if retrieval_metrics is None or answer_metrics is None:
                                raise ValueError(
                                    "Full evaluation requires retrieval "
                                    "and answer metrics"
                                )

                        elif mode == EvaluationRunMode.RETRIEVAL_ONLY:
                            if retrieval_metrics is None or answer_metrics is not None:
                                raise ValueError(
                                    "Retrieval-only evaluation requires only "
                                    "retrieval metrics"
                                )

                        elif mode == EvaluationRunMode.ANSWER_ONLY and (
                            answer_metrics is None or retrieval_metrics is not None
                        ):
                            raise ValueError(
                                "Answer-only evaluation requires only answer metrics"
                            )

                        result = EvaluationRunCaseResult(
                            evaluation_case_id=case.id,
                            status=EvaluationRunCaseStatus.SUCCESS,
                            retrieval_metrics=retrieval_metrics,
                            answer_metrics=answer_metrics,
                        )

                    except asyncio.CancelledError:
                        raise

                    except Exception as exc:
                        result = EvaluationRunCaseResult(
                            evaluation_case_id=case.id,
                            status=EvaluationRunCaseStatus.ERROR,
                            error_type=type(exc).__name__,
                        )

                    updated_run = run.add_result(result)

                    await self._uow.evaluation_runs.update(updated_run)
                    await self._uow.commit()
                    run = updated_run
            except asyncio.CancelledError:
                await self._recover_terminal_run(
                    run_id=run.id,
                    organization_id=organization_id,
                    status=EvaluationRunStatus.CANCELLED,
                )
                raise

            except Exception:
                await self._recover_terminal_run(
                    run_id=run.id,
                    organization_id=organization_id,
                    status=EvaluationRunStatus.FAILED,
                )
                raise

            return run

    async def _persist_terminal_run(
        self,
        run: EvaluationRun,
    ) -> None:
        async def persist() -> None:
            try:
                await self._uow.evaluation_runs.update(run)
                await self._uow.commit()
            except BaseException:
                with suppress(BaseException):
                    await self._uow.rollback()
                raise

        task = asyncio.create_task(persist())

        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(asyncio.CancelledError):
                await asyncio.shield(task)
        except Exception:
            logger.exception(
                "Failed to persist evaluation run terminal status",
                extra={
                    "run_id": str(run.id),
                    "organization_id": str(run.organization_id),
                    "target_status": run.status.value,
                },
            )

        if task.done() and not task.cancelled():
            try:
                task.result()
            except Exception:
                logger.exception(
                    "Failed to persist evaluation run terminal status",
                    extra={
                        "run_id": str(run.id),
                        "organization_id": str(run.organization_id),
                        "target_status": run.status.value,
                    },
                )

    async def _recover_terminal_run(
        self,
        *,
        run_id: UUID,
        organization_id: UUID,
        status: EvaluationRunStatus,
    ) -> None:
        try:
            with suppress(BaseException):
                await self._uow.rollback()

            persisted_run = await self._uow.evaluation_runs.get_by_id(
                run_id=run_id,
                organization_id=organization_id,
            )

            if (
                persisted_run is None
                or persisted_run.status != EvaluationRunStatus.RUNNING
            ):
                return

            terminal_run = (
                persisted_run.cancel()
                if status == EvaluationRunStatus.CANCELLED
                else persisted_run.fail()
            )

            await self._persist_terminal_run(terminal_run)

        except BaseException:
            logger.exception(
                "Failed to recover evaluation run terminal status",
                extra={
                    "run_id": str(run_id),
                    "organization_id": str(organization_id),
                    "target_status": status.value,
                },
            )
