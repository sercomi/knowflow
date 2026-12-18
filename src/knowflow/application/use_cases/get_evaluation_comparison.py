from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.evaluation_comparison import EvaluationComparison


class GetEvaluationComparison:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        organization_id: UUID,
        comparison_id: UUID,
    ) -> EvaluationComparison | None:
        async with self._uow:
            return await self._uow.evaluation_comparisons.get_by_id(
                comparison_id=comparison_id,
                organization_id=organization_id,
            )
