from typing import Protocol
from uuid import UUID

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)


class DocumentChunkRepository(Protocol):
    async def create_many(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
        chunks: tuple[EmbeddedDocumentChunk, ...],
    ) -> None: ...

    async def list_by_version(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
    ) -> tuple[EmbeddedDocumentChunk, ...]: ...

    async def delete_by_version(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
    ) -> None: ...
