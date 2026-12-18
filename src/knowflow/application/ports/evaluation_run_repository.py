from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.evaluation_run import EvaluationRun


class EvaluationRunRepository(Protocol):
    """Repository contract for evaluation runs."""

    async def get_by_id(
        self,
        run_id: UUID,
        organization_id: UUID,
    ) -> EvaluationRun | None:
        """Retrieve an evaluation run within an organization."""

    async def add(self, run: EvaluationRun) -> None:
        """Persist a new evaluation run."""

    async def update(self, run: EvaluationRun) -> None:
        """Persist changes to an existing evaluation run."""
