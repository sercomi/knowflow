from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from knowflow.infrastructure.database.base import Base


class OperationMetricModel(Base):
    __tablename__ = "operation_metrics"

    __table_args__ = (
        Index(
            "ix_operation_metrics_organization_created_at",
            "organization_id",
            "created_at",
        ),
        Index(
            "ix_operation_metrics_operation_created_at",
            "operation",
            "created_at",
        ),
        CheckConstraint(
            "latency_ms >= 0", name="ck_operation_metrics_latency_non_negative"
        ),
        CheckConstraint(
            "input_tokens >= 0", name="ck_operation_metrics_input_tokens_non_negative"
        ),
        CheckConstraint(
            "output_tokens >= 0", name="ck_operation_metrics_output_tokens_non_negative"
        ),
        CheckConstraint(
            "estimated_cost IS NULL OR estimated_cost >= 0",
            name="ck_operation_metrics_cost_non_negative",
        ),
        CheckConstraint(
            "status IN ('success', 'error')",
            name="ck_operation_metrics_status_valid",
        ),
        CheckConstraint(
            "(status = 'success' AND error_type IS NULL) OR "
            "(status = 'error' AND error_type IS NOT NULL AND error_type <> '')",
            name="ck_operation_metrics_error_consistency",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        server_default=func.gen_random_uuid(),
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="RESTRICT"),
        nullable=False,
    )
    operation: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    provider: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    model: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )
    latency_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    output_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    estimated_cost: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 8),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    error_type: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
