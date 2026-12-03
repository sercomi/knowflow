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
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.infrastructure.database.base import Base

if TYPE_CHECKING:
    from knowflow.infrastructure.database.models.document import DocumentModel
    from knowflow.infrastructure.database.models.document_chunk import (
        DocumentChunkModel,
    )
    from knowflow.infrastructure.database.models.user import UserModel


class DocumentVersionModel(Base):
    __tablename__ = "document_versions"

    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "organization_id"],
            ["documents.id", "documents.organization_id"],
            name="fk_document_versions_document_organization",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["created_by"],
            ["users.id"],
            name="fk_document_versions_created_by",
            ondelete="RESTRICT",
        ),
        UniqueConstraint(
            "organization_id",
            "checksum_sha256",
            name="uq_document_versions_organization_checksum",
        ),
        UniqueConstraint(
            "document_id",
            "version_number",
            name="uq_document_versions_document_number",
        ),
        UniqueConstraint(
            "storage_key",
            name="uq_document_versions_storage_key",
        ),
        UniqueConstraint(
            "id",
            "organization_id",
            name="uq_document_versions_id_organization",
        ),
        CheckConstraint(
            "version_number > 0",
            name="ck_document_versions_version_number_positive",
        ),
        CheckConstraint(
            "size_bytes > 0",
            name="ck_document_versions_size_positive",
        ),
        CheckConstraint(
            "checksum_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_document_versions_checksum_format",
        ),
        Index(
            "ix_document_versions_document_id",
            "document_id",
        ),
        Index(
            "ix_document_versions_organization_id",
            "organization_id",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=generate_id,
    )
    document_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    storage_key: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
    )
    original_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    content_type: Mapped[str] = mapped_column(
        String(127),
        nullable=False,
    )
    size_bytes: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )
    checksum_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    created_by: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    document: Mapped[DocumentModel] = relationship(
        back_populates="versions",
        lazy="raise",
    )
    creator: Mapped[UserModel] = relationship(
        lazy="raise",
    )
    chunks: Mapped[list[DocumentChunkModel]] = relationship(
        back_populates="document_version",
        lazy="raise",
        order_by="DocumentChunkModel.chunk_index",
    )
