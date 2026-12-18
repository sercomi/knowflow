from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.evaluation_run import EvaluationRun


class GetEvaluationRun:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        organization_id: UUID,
        run_id: UUID,
    ) -> EvaluationRun | None:
        async with self._uow:
            return await self._uow.evaluation_runs.get_by_id(
                run_id=run_id,
                organization_id=organization_id,
            )
