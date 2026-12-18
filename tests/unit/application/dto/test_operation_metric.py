import dataclasses
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from knowflow.application.dto.operation_metric import OperationMetric


@pytest.fixture
def operation_metric() -> OperationMetric:
    return OperationMetric(
        organization_id=uuid4(),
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


def test_operation_metric_is_created_with_valid_data(
    operation_metric: OperationMetric,
) -> None:
    assert operation_metric.operation == "generation"
    assert operation_metric.provider == "openai"
    assert operation_metric.model == "gpt-4.1-mini"
    assert operation_metric.latency_ms == 1250
    assert operation_metric.input_tokens == 500
    assert operation_metric.output_tokens == 200
    assert operation_metric.estimated_cost == Decimal("0.0015")
    assert operation_metric.status == "success"
    assert operation_metric.error_type is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("operation", ""),
        ("operation", "   "),
        ("provider", ""),
        ("provider", "   "),
        ("model", ""),
        ("model", "   "),
    ],
)
def test_operation_metric_rejects_empty_required_strings(
    operation_metric: OperationMetric,
    field: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(operation_metric, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("latency_ms", -1),
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("estimated_cost", Decimal("-0.01")),
    ],
)
def test_operation_metric_rejects_negative_values(
    operation_metric: OperationMetric,
    field: str,
    value: int | Decimal,
) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(operation_metric, **{field: value})


@pytest.mark.parametrize("status", ["pending", "failed", "unknown", ""])
def test_operation_metric_rejects_invalid_status(
    operation_metric: OperationMetric,
    status: str,
) -> None:
    with pytest.raises(ValueError, match="status must be success or error"):
        dataclasses.replace(operation_metric, status=status)


def test_operation_metric_rejects_error_type_for_success(
    operation_metric: OperationMetric,
) -> None:
    with pytest.raises(ValueError, match="successful operations"):
        dataclasses.replace(operation_metric, error_type="TimeoutError")


def test_operation_metric_rejects_error_without_error_type(
    operation_metric: OperationMetric,
) -> None:
    with pytest.raises(ValueError, match="failed operations"):
        dataclasses.replace(operation_metric, status="error")


def test_operation_metric_accepts_error_status_with_error_type(
    operation_metric: OperationMetric,
) -> None:
    metric = dataclasses.replace(
        operation_metric,
        status="error",
        error_type="TimeoutError",
    )

    assert metric.status == "error"
    assert metric.error_type == "TimeoutError"


def test_operation_metric_is_immutable(
    operation_metric: OperationMetric,
) -> None:
    with pytest.raises(AttributeError):
        operation_metric.status = "error"  # type: ignore[misc]
