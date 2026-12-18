from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.ports.metrics_recorder import MetricsRecorder
from knowflow.infrastructure.database.models.operation_metric import (
    OperationMetricModel,
)


class SqlAlchemyMetricsRecorder(MetricsRecorder):
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._session_factory = session_factory

    async def record(self, metric: OperationMetric) -> None:
        async with self._session_factory() as session:
            model = OperationMetricModel(
                organization_id=metric.organization_id,
                operation=metric.operation,
                provider=metric.provider,
                model=metric.model,
                latency_ms=metric.latency_ms,
                input_tokens=metric.input_tokens,
                output_tokens=metric.output_tokens,
                estimated_cost=metric.estimated_cost,
                status=metric.status,
                error_type=metric.error_type,
                created_at=metric.created_at,
            )

            session.add(model)

            await session.commit()
