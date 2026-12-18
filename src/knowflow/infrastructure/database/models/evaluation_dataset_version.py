from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.evaluation_dataset import (
        EvaluationDatasetModel,
    )
    from knowflow.infrastructure.database.models.evaluation_dataset_case import (
        EvaluationDatasetCaseModel,
    )


class EvaluationDatasetVersionModel(Base):
    __tablename__ = "evaluation_dataset_versions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_id", "organization_id"],
            [
                "evaluation_datasets.id",
                "evaluation_datasets.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_dataset_versions_dataset_organization",
        ),
        UniqueConstraint(
            "dataset_id",
            "version_number",
            name="uq_evaluation_dataset_versions_dataset_version",
        ),
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_evaluation_dataset_versions_id_organization",
        ),
        UniqueConstraint(
            "id",
            "dataset_id",
            "organization_id",
            name="uq_evaluation_dataset_versions_id_dataset_organization",
        ),
        Index(
            "uq_evaluation_dataset_versions_one_draft",
            "dataset_id",
            unique=True,
            postgresql_where=text("status = 'draft'"),
        ),
        CheckConstraint(
            "version_number > 0",
            name="ck_evaluation_dataset_versions_version_number_positive",
        ),
        CheckConstraint(
            "status IN ('draft', 'published')",
            name="ck_evaluation_dataset_versions_status",
        ),
        Index(
            "ix_evaluation_dataset_versions_organization_id",
            "organization_id",
        ),
        Index(
            "ix_evaluation_dataset_versions_dataset_id",
            "dataset_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    dataset_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="draft",
        server_default="draft",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    dataset: Mapped[EvaluationDatasetModel] = relationship(
        back_populates="versions",
        lazy="raise",
    )

    cases: Mapped[list[EvaluationDatasetCaseModel]] = relationship(
        back_populates="dataset_version",
        lazy="raise",
        cascade="all, delete-orphan",
    )
