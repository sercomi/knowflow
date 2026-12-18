from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import ForeignKeyConstraint, Index, and_
from sqlalchemy.orm import Mapped, foreign, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.infrastructure.database.base import Base
from knowflow.infrastructure.database.models.document_chunk import (
    DocumentChunkModel,
)

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.evaluation_dataset_case import (
        EvaluationDatasetCaseModel,
    )


class EvaluationDatasetExpectedCitationModel(Base):
    __tablename__ = "evaluation_dataset_expected_citations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["evaluation_case_id", "organization_id"],
            [
                "evaluation_dataset_cases.id",
                "evaluation_dataset_cases.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_dataset_expected_citations_case_organization",
        ),
        ForeignKeyConstraint(
            ["document_chunk_id", "organization_id"],
            [
                "document_chunks.id",
                "document_chunks.organization_id",
            ],
            ondelete="RESTRICT",
            name="fk_evaluation_dataset_expected_citations_chunk_organization",
        ),
        Index(
            "ix_evaluation_dataset_expected_citations_organization_id",
            "organization_id",
        ),
        Index(
            "ix_evaluation_dataset_expected_citations_document_chunk_id",
            "document_chunk_id",
        ),
    )

    evaluation_case_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
    )
    document_chunk_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    evaluation_case: Mapped[EvaluationDatasetCaseModel] = relationship(
        back_populates="expected_citations",
        lazy="raise",
    )
    document_chunk: Mapped[DocumentChunkModel] = relationship(
        primaryjoin=lambda: and_(
            DocumentChunkModel.id
            == foreign(EvaluationDatasetExpectedCitationModel.document_chunk_id),
            DocumentChunkModel.organization_id
            == EvaluationDatasetExpectedCitationModel.organization_id,
        ),
        lazy="raise",
    )
