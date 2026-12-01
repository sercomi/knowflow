from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.document import Document


class DocumentRepository(Protocol):
    async def create(self, document: Document) -> None: ...

    async def get_by_id(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> Document | None: ...

    async def list_by_organization(
        self,
        organization_id: UUID,
        offset: int,
        limit: int,
    ) -> list[Document]: ...

    async def update(
        self,
        document: Document,
        organization_id: UUID,
    ) -> None: ...

    async def get_by_id_including_inactive(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> Document | None: ...
