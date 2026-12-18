from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from knowflow.domain.entities.organization import Organization
from knowflow.infrastructure.database.models.operation_metric import (
    OperationMetricModel,
)
from knowflow.infrastructure.database.repositories.organization_repository import (
    SqlAlchemyOrganizationRepository,
)


async def create_organization(session) -> Organization:
    organization = Organization(name=f"Test Organization {uuid4()}")

    repository = SqlAlchemyOrganizationRepository(session)
    await repository.create(organization)
    await session.flush()

    return organization


def create_metric(organization_id) -> OperationMetricModel:
    return OperationMetricModel(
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
    )


@pytest.mark.integration
async def test_create_operation_metric(session) -> None:
    organization = await create_organization(session)
    metric = create_metric(organization.id)

    session.add(metric)
    await session.flush()

    result = await session.scalar(
        select(OperationMetricModel).where(OperationMetricModel.id == metric.id)
    )

    assert result is not None
    assert result.organization_id == organization.id
    assert result.operation == "generation"
    assert result.provider == "openai"
    assert result.model == "gpt-4.1-mini"
    assert result.latency_ms == 1250
    assert result.input_tokens == 500
    assert result.output_tokens == 200
    assert result.estimated_cost == Decimal("0.0015")
    assert result.status == "success"
    assert result.error_type is None
    assert result.created_at is not None


@pytest.mark.integration
async def test_create_operation_metric_without_provider_or_model(
    session,
) -> None:
    organization = await create_organization(session)

    metric = OperationMetricModel(
        organization_id=organization.id,
        operation="retrieval",
        provider=None,
        model=None,
        latency_ms=100,
        input_tokens=0,
        output_tokens=0,
        estimated_cost=None,
        status="success",
        error_type=None,
    )

    session.add(metric)
    await session.flush()

    assert metric.id is not None


@pytest.mark.integration
async def test_create_operation_metric_rejects_unknown_organization(
    session,
) -> None:
    metric = create_metric(uuid4())

    session.add(metric)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("latency_ms", -1),
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("estimated_cost", Decimal("-0.01")),
    ],
)
async def test_create_operation_metric_rejects_negative_values(
    session,
    field: str,
    value: int | Decimal,
) -> None:
    organization = await create_organization(session)
    metric = create_metric(organization.id)

    setattr(metric, field, value)
    session.add(metric)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


@pytest.mark.integration
@pytest.mark.parametrize("status", ["pending", "failed", "unknown"])
async def test_create_operation_metric_rejects_invalid_status(
    session,
    status: str,
) -> None:
    organization = await create_organization(session)
    metric = create_metric(organization.id)
    metric.status = status

    session.add(metric)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        ("success", "TimeoutError"),
        ("error", None),
        ("error", ""),
    ],
)
async def test_create_operation_metric_rejects_inconsistent_error_data(
    session,
    status: str,
    error_type: str | None,
) -> None:
    organization = await create_organization(session)
    metric = create_metric(organization.id)
    metric.status = status
    metric.error_type = error_type

    session.add(metric)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()
