from typing import Protocol
from uuid import UUID

from knowflow.application.dto.chunk_search_result import ChunkSearchResult


class ChunkSearchRepository(Protocol):
    async def semantic_search(
        self,
        *,
        organization_id: UUID,
        query_embedding: tuple[float, ...],
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]: ...

    async def full_text_search(
        self,
        *,
        organization_id: UUID,
        query: str,
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]: ...

    async def hybrid_search(
        self,
        *,
        organization_id: UUID,
        query: str,
        query_embedding: tuple[float, ...],
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]: ...
