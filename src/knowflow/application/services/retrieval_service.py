from uuid import UUID, uuid4

from knowflow.application.dto.chunk_search_result import ChunkSearchResult
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)


class RetrievalService:
    def __init__(
        self,
        *,
        uow: UnitOfWork,
        embedding_service: EmbeddingGenerationService,
    ) -> None:
        self._uow = uow
        self._embedding_service = embedding_service

    async def retrieve(
        self,
        *,
        organization_id: UUID,
        query: str,
        limit: int,
    ) -> tuple[RetrievedContext, ...]:
        if not query or not query.strip():
            raise ValueError("query must not be empty")

        if limit < 1:
            raise ValueError("limit must be greater than or equal to 1")

        embeddings = await self._embedding_service.generate(
            texts=(query,),
        )

        if len(embeddings) != 1:
            raise ValueError("Expected exactly one query embedding")

        async with self._uow:
            results: tuple[
                ChunkSearchResult, ...
            ] = await self._uow.chunk_search.hybrid_search(
                organization_id=organization_id,
                query=query,
                query_embedding=embeddings[0].vector,
                limit=limit,
            )

        return tuple(
            RetrievedContext(
                evidence_id=f"ev_{uuid4().hex}",
                document_id=result.document_id,
                document_version_id=result.document_version_id,
                chunk_index=result.chunk_index,
                content=result.content,
                page_numbers=result.page_numbers,
                start_char=result.start_char,
                end_char=result.end_char,
                score=result.score,
            )
            for result in results
        )
