import logging

from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.ports.metrics_recorder import MetricsRecorder

logger = logging.getLogger(__name__)


class SafeMetricsRecorder(MetricsRecorder):
    def __init__(self, recorder: MetricsRecorder) -> None:
        self._recorder = recorder

    async def record(self, metric: OperationMetric) -> None:
        try:
            await self._recorder.record(metric)
        except Exception:
            logger.exception(
                "Failed to persist operation metric",
                extra={
                    "organization_id": str(metric.organization_id),
                    "operation": metric.operation,
                },
            )
