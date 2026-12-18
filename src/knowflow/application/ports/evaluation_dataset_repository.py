from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.evaluation_dataset import EvaluationDataset


class EvaluationDatasetRepository(Protocol):
    """Repository contract for evaluation datasets."""

    async def get_by_id(
        self,
        dataset_id: UUID,
        organization_id: UUID,
    ) -> EvaluationDataset | None:
        """Retrieve an evaluation dataset within an organization."""

    async def add(self, dataset: EvaluationDataset) -> None:
        """Persist a new evaluation dataset."""

    async def update(self, dataset: EvaluationDataset) -> None:
        """Persist changes to an existing evaluation dataset."""
