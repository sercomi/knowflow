from typing import Protocol
from uuid import UUID

from knowflow.application.dto.evaluation_pipeline_result import (
    EvaluationPipelineResult,
)
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)


class EvaluationPipelineExecutor(Protocol):
    async def execute(
        self,
        *,
        organization_id: UUID,
        case: EvaluationDatasetCase,
        mode: EvaluationRunMode,
        config: EvaluationRunConfig,
    ) -> EvaluationPipelineResult: ...
