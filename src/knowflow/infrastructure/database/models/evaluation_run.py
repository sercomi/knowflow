from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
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
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.evaluation_dataset_version import (
        EvaluationDatasetVersionModel,
    )
    from knowflow.infrastructure.database.models.evaluation_run_case import (
        EvaluationRunCaseModel,
    )


class EvaluationRunModel(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_version_id", "dataset_id", "organization_id"],
            [
                "evaluation_dataset_versions.id",
                "evaluation_dataset_versions.dataset_id",
                "evaluation_dataset_versions.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_runs_version_dataset_organization",
        ),
        ForeignKeyConstraint(
            ["dataset_id", "organization_id"],
            [
                "evaluation_datasets.id",
                "evaluation_datasets.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_runs_dataset_organization",
        ),
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_evaluation_runs_id_organization",
        ),
        UniqueConstraint(
            "id",
            "dataset_version_id",
            "organization_id",
            name="uq_evaluation_runs_id_version_organization",
        ),
        CheckConstraint(
            "mode IN ('full', 'retrieval_only', 'answer_only')",
            name="ck_evaluation_runs_mode",
        ),
        CheckConstraint(
            "status IN ("
            "'running', 'completed', 'completed_with_errors', "
            "'failed', 'cancelled'"
            ")",
            name="ck_evaluation_runs_status",
        ),
        Index(
            "ix_evaluation_runs_organization_id",
            "organization_id",
        ),
        Index(
            "ix_evaluation_runs_dataset_id",
            "dataset_id",
        ),
        Index(
            "ix_evaluation_runs_dataset_version_id",
            "dataset_version_id",
        ),
        Index(
            "ix_evaluation_runs_organization_created_at",
            "organization_id",
            "created_at",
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
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    dataset_version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    mode: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="running",
        server_default="running",
    )
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )
    summary: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    dataset_version: Mapped[EvaluationDatasetVersionModel] = relationship(
        foreign_keys=lambda: [
            EvaluationRunModel.dataset_version_id,
            EvaluationRunModel.dataset_id,
            EvaluationRunModel.organization_id,
        ],
        lazy="raise",
    )
    cases: Mapped[list[EvaluationRunCaseModel]] = relationship(
        back_populates="evaluation_run",
        lazy="raise",
        cascade="all, delete-orphan",
    )
