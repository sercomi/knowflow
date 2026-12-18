from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    DateTime,
    ForeignKeyConstraint,
    Index,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from .evaluation_dataset_expected_citation import (
        EvaluationDatasetExpectedCitationModel,
    )
    from .evaluation_dataset_relevant_chunk import (
        EvaluationDatasetRelevantChunkModel,
    )
    from .evaluation_dataset_version import EvaluationDatasetVersionModel


class EvaluationDatasetCaseModel(Base):
    __tablename__ = "evaluation_dataset_cases"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dataset_version_id", "organization_id"],
            [
                "evaluation_dataset_versions.id",
                "evaluation_dataset_versions.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_dataset_cases_version_organization",
        ),
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_evaluation_dataset_cases_id_organization",
        ),
        UniqueConstraint(
            "dataset_version_id",
            "id",
            "organization_id",
            name="uq_evaluation_dataset_cases_version_id_organization",
        ),
        Index(
            "ix_evaluation_dataset_cases_organization_id",
            "organization_id",
        ),
        Index(
            "ix_evaluation_dataset_cases_dataset_version_id",
            "dataset_version_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    dataset_version_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    dataset_version: Mapped[EvaluationDatasetVersionModel] = relationship(
        back_populates="cases",
        lazy="raise",
    )

    relevant_chunks: Mapped[list[EvaluationDatasetRelevantChunkModel]] = relationship(
        back_populates="evaluation_case",
        lazy="raise",
        cascade="all, delete-orphan",
    )

    expected_citations: Mapped[list[EvaluationDatasetExpectedCitationModel]] = (
        relationship(
            back_populates="evaluation_case",
            lazy="raise",
            cascade="all, delete-orphan",
        )
    )
