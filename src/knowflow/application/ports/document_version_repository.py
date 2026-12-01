from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.document_version import DocumentVersion


class DocumentVersionRepository(Protocol):
    async def create(self, version: DocumentVersion) -> None: ...

    async def get_by_id(
        self,
        version_id: UUID,
        organization_id: UUID,
    ) -> DocumentVersion | None: ...

    async def get_by_checksum(
        self,
        organization_id: UUID,
        checksum_sha256: str,
    ) -> DocumentVersion | None: ...

    async def list_by_document(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> list[DocumentVersion]: ...
