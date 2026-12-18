from abc import ABC, abstractmethod
from uuid import UUID

from knowflow.domain.entities.evaluation_comparison import EvaluationComparison


class EvaluationComparisonRepository(ABC):
    @abstractmethod
    async def add(self, comparison: EvaluationComparison) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_by_id(
        self,
        comparison_id: UUID,
        organization_id: UUID,
    ) -> EvaluationComparison | None:
        raise NotImplementedError
