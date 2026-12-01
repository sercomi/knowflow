from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.infrastructure.database.models import (
    DocumentModel,
    DocumentVersionModel,
)


class SqlAlchemyDocumentVersionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, version: DocumentVersion) -> None:
        model = DocumentVersionModel(
            id=version.id,
            document_id=version.document_id,
            organization_id=version.organization_id,
            version_number=version.version_number,
            storage_key=version.storage_key,
            original_filename=version.original_filename,
            content_type=version.content_type,
            size_bytes=version.size_bytes,
            checksum_sha256=version.checksum_sha256,
            created_by=version.created_by,
            created_at=version.created_at,
        )
        self._session.add(model)

    async def get_by_id(
        self,
        version_id: UUID,
        organization_id: UUID,
    ) -> DocumentVersion | None:
        statement = select(DocumentVersionModel).where(
            DocumentVersionModel.id == version_id,
            DocumentVersionModel.organization_id == organization_id,
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    async def get_by_checksum(
        self,
        organization_id: UUID,
        checksum_sha256: str,
    ) -> DocumentVersion | None:
        statement = select(DocumentVersionModel).where(
            DocumentVersionModel.organization_id == organization_id,
            DocumentVersionModel.checksum_sha256 == checksum_sha256.lower(),
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    async def list_by_document(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> list[DocumentVersion]:
        statement = (
            select(DocumentVersionModel)
            .join(
                DocumentModel,
                (DocumentVersionModel.document_id == DocumentModel.id)
                & (
                    DocumentVersionModel.organization_id
                    == DocumentModel.organization_id
                ),
            )
            .where(
                DocumentVersionModel.document_id == document_id,
                DocumentVersionModel.organization_id == organization_id,
                DocumentModel.is_active.is_(True),
            )
            .order_by(DocumentVersionModel.version_number.desc())
        )

        result = await self._session.execute(statement)
        models = result.scalars().all()

        return [self._to_domain(model) for model in models]

    @staticmethod
    def _to_domain(model: DocumentVersionModel) -> DocumentVersion:
        return DocumentVersion(
            id=model.id,
            document_id=model.document_id,
            organization_id=model.organization_id,
            version_number=model.version_number,
            storage_key=model.storage_key,
            original_filename=model.original_filename,
            content_type=model.content_type,
            size_bytes=model.size_bytes,
            checksum_sha256=model.checksum_sha256,
            created_by=model.created_by,
            created_at=model.created_at,
        )
