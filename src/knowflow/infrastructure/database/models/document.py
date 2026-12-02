from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.document_version import (
        DocumentVersionModel,
    )
    from knowflow.infrastructure.database.models.organization import OrganizationModel


class DocumentModel(Base):
    __tablename__ = "documents"

    __table_args__ = (
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_documents_id_organization",
        ),
        Index("ix_documents_organization_id", "organization_id"),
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
    description: Mapped[str | None] = mapped_column(
        String(2000),
        nullable=True,
    )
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
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    organization: Mapped[OrganizationModel] = relationship(
        back_populates="documents",
        lazy="raise",
    )
    versions: Mapped[list[DocumentVersionModel]] = relationship(
        back_populates="document",
        lazy="raise",
        order_by="DocumentVersionModel.version_number",
    )
