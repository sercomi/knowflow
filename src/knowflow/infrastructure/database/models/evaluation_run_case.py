from __future__ import annotations

from uuid import UUID

from sqlalchemy import ForeignKeyConstraint, Index, UniqueConstraint, and_
from sqlalchemy.orm import Mapped, foreign, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.infrastructure.database.base import Base
from knowflow.infrastructure.database.models.evaluation_dataset_case import (
    EvaluationDatasetCaseModel,
)
from knowflow.infrastructure.database.models.evaluation_run import (
    EvaluationRunModel,
)
from knowflow.infrastructure.database.models.evaluation_run_case_result import (
    EvaluationRunCaseResultModel,
)


class EvaluationRunCaseModel(Base):
    __tablename__ = "evaluation_run_cases"
    __table_args__ = (
        ForeignKeyConstraint(
            ["evaluation_run_id", "dataset_version_id", "organization_id"],
            [
                "evaluation_runs.id",
                "evaluation_runs.dataset_version_id",
                "evaluation_runs.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_run_cases_run_version_organization",
        ),
        ForeignKeyConstraint(
            ["dataset_version_id", "evaluation_case_id", "organization_id"],
            [
                "evaluation_dataset_cases.dataset_version_id",
                "evaluation_dataset_cases.id",
                "evaluation_dataset_cases.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_run_cases_case_version_organization",
        ),
        Index(
            "ix_evaluation_run_cases_organization_id",
            "organization_id",
        ),
        Index(
            "ix_evaluation_run_cases_evaluation_case_id",
            "evaluation_case_id",
        ),
        UniqueConstraint(
            "evaluation_run_id",
            "evaluation_case_id",
            "organization_id",
            name="uq_evaluation_run_cases_run_case_organization",
        ),
        UniqueConstraint(
            "evaluation_run_id",
            "dataset_version_id",
            "evaluation_case_id",
            "organization_id",
            name="uq_evaluation_run_cases_run_version_case_organization",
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
    evaluation_run: Mapped[EvaluationRunModel] = relationship(
        "EvaluationRunModel",
        primaryjoin=lambda: and_(
            EvaluationRunModel.id == foreign(EvaluationRunCaseModel.evaluation_run_id),
            EvaluationRunModel.organization_id
            == EvaluationRunCaseModel.organization_id,
        ),
        back_populates="cases",
        lazy="raise",
    )
    evaluation_case: Mapped[EvaluationDatasetCaseModel] = relationship(
        primaryjoin=lambda: and_(
            EvaluationDatasetCaseModel.id
            == foreign(EvaluationRunCaseModel.evaluation_case_id),
            EvaluationDatasetCaseModel.organization_id
            == EvaluationRunCaseModel.organization_id,
        ),
        lazy="raise",
    )
    result: Mapped[EvaluationRunCaseResultModel | None] = relationship(
        back_populates="run_case",
        lazy="raise",
        cascade="all, delete-orphan",
        uselist=False,
    )
