from datetime import datetime
from typing import TypedDict
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base


class MetricComparisonData(TypedDict):
    baseline_value: float | None
    candidate_value: float | None
    difference: float | None
    threshold: float
    status: str


class EvaluationComparisonSummaryData(TypedDict):
    total_metrics: int
    comparable_metrics: int
    improved_metrics: int
    regressed_metrics: int
    unchanged_metrics: int
    not_comparable_metrics: int
    status: str


class EvaluationComparisonModel(Base):
    __tablename__ = "evaluation_comparisons"
    __table_args__ = (
        ForeignKeyConstraint(
            ["baseline_run_id", "organization_id"],
            ["evaluation_runs.id", "evaluation_runs.organization_id"],
            ondelete="RESTRICT",
            name="fk_evaluation_comparisons_baseline_run_organization",
        ),
        ForeignKeyConstraint(
            ["candidate_run_id", "organization_id"],
            ["evaluation_runs.id", "evaluation_runs.organization_id"],
            ondelete="RESTRICT",
            name="fk_evaluation_comparisons_candidate_run_organization",
        ),
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_evaluation_comparisons_id_organization",
        ),
        CheckConstraint(
            "baseline_run_id != candidate_run_id",
            name="ck_evaluation_comparisons_different_runs",
        ),
        CheckConstraint(
            "status IN ('improved', 'unchanged', 'regression_detected', "
            "'partially_comparable')",
            name="ck_evaluation_comparisons_status",
        ),
        Index(
            "ix_evaluation_comparisons_organization_created_at",
            "organization_id",
            "created_at",
        ),
        Index(
            "ix_evaluation_comparisons_baseline_run_id",
            "baseline_run_id",
        ),
        Index(
            "ix_evaluation_comparisons_candidate_run_id",
            "candidate_run_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    baseline_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    candidate_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    thresholds: Mapped[dict[str, float]] = mapped_column(
        JSONB,
        nullable=False,
    )
    metrics: Mapped[dict[str, MetricComparisonData]] = mapped_column(
        JSONB,
        nullable=False,
    )
    summary: Mapped[EvaluationComparisonSummaryData] = mapped_column(
        JSONB,
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
