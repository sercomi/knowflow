from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.conftest import AuthenticatedOrganization

from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.infrastructure.database.models.operation_metric import (
    OperationMetricModel,
)
from knowflow.infrastructure.observability.sqlalchemy_metrics_recorder import (
    SqlAlchemyMetricsRecorder,
)


def build_operation_metric(organization_id) -> OperationMetric:
    return OperationMetric(
        organization_id=organization_id,
        operation="generation",
        provider="openai",
        model="gpt-4.1-mini",
        latency_ms=1250,
        input_tokens=500,
        output_tokens=200,
        estimated_cost=Decimal("0.0015"),
        status="success",
        error_type=None,
        created_at=datetime.now(UTC),
    )


@pytest.mark.integration
async def test_record_operation_metric(
    session_factory: async_sessionmaker[AsyncSession],
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    metric = build_operation_metric(
        authenticated_organization.organization_id,
    )
    recorder = SqlAlchemyMetricsRecorder(session_factory)

    await recorder.record(metric)

    async with session_factory() as session:
        result = await session.scalar(
            select(OperationMetricModel).where(
                OperationMetricModel.organization_id
                == authenticated_organization.organization_id,
            )
        )

    assert result is not None
    assert result.operation == "generation"
    assert result.provider == "openai"
    assert result.model == "gpt-4.1-mini"
    assert result.latency_ms == 1250
    assert result.input_tokens == 500
    assert result.output_tokens == 200
    assert result.estimated_cost == Decimal("0.0015")
    assert result.status == "success"
    assert result.error_type is None
    assert result.created_at == metric.created_at


@pytest.mark.integration
async def test_record_operation_metric_uses_independent_session(
    session: AsyncSession,
    session_factory: async_sessionmaker[AsyncSession],
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    metric = build_operation_metric(
        authenticated_organization.organization_id,
    )
    recorder = SqlAlchemyMetricsRecorder(session_factory)

    await recorder.record(metric)

    assert not session.in_transaction()

    async with session_factory() as verification_session:
        result = await verification_session.scalar(
            select(OperationMetricModel).where(
                OperationMetricModel.organization_id
                == authenticated_organization.organization_id,
            )
        )

    assert result is not None


@pytest.mark.integration
async def test_record_operation_metric_propagates_database_errors(
    session_factory: async_sessionmaker[AsyncSession],
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    metric = build_operation_metric(
        authenticated_organization.organization_id,
    )

    session = MagicMock()
    session.commit = AsyncMock(side_effect=RuntimeError("Database unavailable"))
    session.add = MagicMock()

    session_context = MagicMock()
    session_context.__aenter__ = AsyncMock(return_value=session)
    session_context.__aexit__ = AsyncMock(return_value=None)

    factory = MagicMock(return_value=session_context)
    recorder = SqlAlchemyMetricsRecorder(factory)

    with pytest.raises(RuntimeError, match="Database unavailable"):
        await recorder.record(metric)
