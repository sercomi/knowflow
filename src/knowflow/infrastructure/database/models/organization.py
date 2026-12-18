from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import Boolean, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.document import DocumentModel
    from knowflow.infrastructure.database.models.evaluation_dataset import (
        EvaluationDatasetModel,
    )
    from knowflow.infrastructure.database.models.membership import MembershipModel


class OrganizationModel(Base):
    __tablename__ = "organizations"

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    memberships: Mapped[list[MembershipModel]] = relationship(
        back_populates="organization",
        lazy="raise",
    )

    documents: Mapped[list[DocumentModel]] = relationship(
        back_populates="organization",
        lazy="raise",
    )

    evaluation_datasets: Mapped[list[EvaluationDatasetModel]] = relationship(
        back_populates="organization",
        lazy="raise",
    )
