from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.evaluation_dataset_version import (
        EvaluationDatasetVersionModel,
    )
    from knowflow.infrastructure.database.models.organization import OrganizationModel


class EvaluationDatasetModel(Base):
    __tablename__ = "evaluation_datasets"
    __table_args__ = (
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_evaluation_datasets_id_organization",
        ),
        Index(
            "ix_evaluation_datasets_organization_id",
            "organization_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="RESTRICT"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    organization: Mapped[OrganizationModel] = relationship(
        back_populates="evaluation_datasets",
        lazy="raise",
    )
    versions: Mapped[list[EvaluationDatasetVersionModel]] = relationship(
        back_populates="dataset",
        lazy="raise",
        cascade="all, delete-orphan",
    )
