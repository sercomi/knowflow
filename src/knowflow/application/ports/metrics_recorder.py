from typing import Protocol

from knowflow.application.dto.operation_metric import OperationMetric


class MetricsRecorder(Protocol):
    async def record(self, metric: OperationMetric) -> None:
        """Persist an operation metric."""
