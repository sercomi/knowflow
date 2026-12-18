from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    ForeignKeyConstraint,
    Index,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.evaluation_run_case import (
        EvaluationRunCaseModel,
    )


class EvaluationRunCaseResultModel(Base):
    __tablename__ = "evaluation_run_case_results"
    __table_args__ = (
        ForeignKeyConstraint(
            [
                "evaluation_run_id",
                "dataset_version_id",
                "evaluation_case_id",
                "organization_id",
            ],
            [
                "evaluation_run_cases.evaluation_run_id",
                "evaluation_run_cases.dataset_version_id",
                "evaluation_run_cases.evaluation_case_id",
                "evaluation_run_cases.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_run_case_results_run_case_version",
        ),
        CheckConstraint(
            "status IN ('success', 'error')",
            name="ck_evaluation_run_case_results_status",
        ),
        CheckConstraint(
            """
            (
                status = 'success'
                AND error_type IS NULL
                AND (
                    retrieval_metrics IS NOT NULL
                    OR answer_metrics IS NOT NULL
                )
            )
            OR
            (
                status = 'error'
                AND error_type IS NOT NULL
                AND length(trim(error_type)) > 0
            )
            """,
            name="ck_evaluation_run_case_results_consistency",
        ),
        Index(
            "ix_evaluation_run_case_results_organization_id",
            "organization_id",
        ),
    )

    evaluation_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
    )
    evaluation_case_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    dataset_version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    retrieval_metrics: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    answer_metrics: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    error_type: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    run_case: Mapped[EvaluationRunCaseModel] = relationship(
        back_populates="result",
        lazy="raise",
    )
