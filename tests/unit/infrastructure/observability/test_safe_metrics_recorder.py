from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.infrastructure.observability.safe_metrics_recorder import (
    SafeMetricsRecorder,
)


def build_operation_metric() -> OperationMetric:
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


@pytest.mark.unit
async def test_record_delegates_to_recorder() -> None:
    recorder = AsyncMock()
    safe_recorder = SafeMetricsRecorder(recorder)
    metric = build_operation_metric()

    await safe_recorder.record(metric)

    recorder.record.assert_awaited_once_with(metric)


@pytest.mark.unit
async def test_record_swallows_recorder_errors() -> None:
    recorder = AsyncMock()
    recorder.record.side_effect = RuntimeError("Database unavailable")
    safe_recorder = SafeMetricsRecorder(recorder)

    await safe_recorder.record(build_operation_metric())


@pytest.mark.unit
async def test_record_logs_recorder_errors(caplog) -> None:
    recorder = AsyncMock()
    recorder.record.side_effect = RuntimeError("Database unavailable")
    safe_recorder = SafeMetricsRecorder(recorder)

    with caplog.at_level("ERROR"):
        await safe_recorder.record(build_operation_metric())

    assert "Failed to persist operation metric" in caplog.text
    assert "Database unavailable" in caplog.text
