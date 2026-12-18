from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID


@dataclass(frozen=True, slots=True)
class OperationMetric:
    organization_id: UUID
    operation: str
    provider: str | None
    model: str | None
    latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost: Decimal | None
    status: str
    error_type: str | None
    created_at: datetime

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("operation must not be empty")

        if self.provider is not None and not self.provider.strip():
            raise ValueError("provider must not be empty")

        if self.model is not None and not self.model.strip():
            raise ValueError("model must not be empty")

        if self.latency_ms < 0:
            raise ValueError("latency_ms must not be negative")

        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must not be negative")

        if self.estimated_cost is not None and self.estimated_cost < 0:
            raise ValueError("estimated_cost must not be negative")

        if self.status not in {"success", "error"}:
            raise ValueError("status must be success or error")

        if self.status == "success" and self.error_type is not None:
            raise ValueError("successful operations must not have an error_type")

        if self.status == "error" and not self.error_type:
            raise ValueError("failed operations must have an error_type")
