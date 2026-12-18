from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from knowflow.application.dto.chunk_search_result import ChunkSearchResult
from knowflow.application.ports.chunk_search_repository import ChunkSearchRepository
from knowflow.infrastructure.database.models.document import DocumentModel
from knowflow.infrastructure.database.models.document_chunk import DocumentChunkModel
from knowflow.infrastructure.database.models.document_version import (
    DocumentVersionModel,
)


class SqlAlchemyChunkSearchRepository(ChunkSearchRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def semantic_search(
        self,
        *,
        organization_id: UUID,
        query_embedding: tuple[float, ...],
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]:
        self._validate_limit(limit)

        latest_version = aliased(DocumentVersionModel)

        latest_version_number = (
            select(func.max(latest_version.version_number))
            .where(
                latest_version.document_id == DocumentVersionModel.document_id,
                latest_version.organization_id == DocumentVersionModel.organization_id,
            )
            .correlate(DocumentVersionModel)
            .scalar_subquery()
        )

        distance = DocumentChunkModel.embedding.cosine_distance(list(query_embedding))

        statement = (
            select(
                DocumentChunkModel.id.label("chunk_id"),
                DocumentModel.id.label("document_id"),
                DocumentVersionModel.id.label("document_version_id"),
                DocumentChunkModel.chunk_index,
                DocumentChunkModel.content,
                DocumentChunkModel.start_char,
                DocumentChunkModel.end_char,
                DocumentChunkModel.page_numbers,
                (1.0 - distance).label("score"),
            )
            .join(
                DocumentVersionModel,
                (DocumentChunkModel.document_version_id == DocumentVersionModel.id)
                & (
                    DocumentChunkModel.organization_id
                    == DocumentVersionModel.organization_id
                ),
            )
            .join(
                DocumentModel,
                (DocumentVersionModel.document_id == DocumentModel.id)
                & (
                    DocumentVersionModel.organization_id
                    == DocumentModel.organization_id
                ),
            )
            .where(
                DocumentChunkModel.organization_id == organization_id,
                DocumentVersionModel.organization_id == organization_id,
                DocumentModel.organization_id == organization_id,
                DocumentModel.is_active.is_(True),
                DocumentVersionModel.version_number == latest_version_number,
                DocumentChunkModel.embedding.is_not(None),
            )
            .order_by(distance.asc(), DocumentChunkModel.id.asc())
            .limit(limit)
        )

        result = await self._session.execute(statement)

        return tuple(self._to_search_result(row) for row in result.mappings().all())

    async def full_text_search(
        self,
        *,
        organization_id: UUID,
        query: str,
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]:
        self._validate_limit(limit)

        if not query.strip():
            return ()

        latest_version = aliased(DocumentVersionModel)

        latest_version_number = (
            select(func.max(latest_version.version_number))
            .where(
                latest_version.document_id == DocumentVersionModel.document_id,
                latest_version.organization_id == DocumentVersionModel.organization_id,
            )
            .correlate(DocumentVersionModel)
            .scalar_subquery()
        )

        search_vector = func.to_tsvector(
            "simple",
            DocumentChunkModel.content,
        )
        search_query = func.plainto_tsquery("simple", query)
        score = func.ts_rank_cd(search_vector, search_query)

        statement = (
            select(
                DocumentChunkModel.id.label("chunk_id"),
                DocumentModel.id.label("document_id"),
                DocumentVersionModel.id.label("document_version_id"),
                DocumentChunkModel.chunk_index,
                DocumentChunkModel.content,
                DocumentChunkModel.start_char,
                DocumentChunkModel.end_char,
                DocumentChunkModel.page_numbers,
                score.label("score"),
            )
            .join(
                DocumentVersionModel,
                (DocumentChunkModel.document_version_id == DocumentVersionModel.id)
                & (
                    DocumentChunkModel.organization_id
                    == DocumentVersionModel.organization_id
                ),
            )
            .join(
                DocumentModel,
                (DocumentVersionModel.document_id == DocumentModel.id)
                & (
                    DocumentVersionModel.organization_id
                    == DocumentModel.organization_id
                ),
            )
            .where(
                DocumentChunkModel.organization_id == organization_id,
                DocumentVersionModel.organization_id == organization_id,
                DocumentModel.organization_id == organization_id,
                DocumentModel.is_active.is_(True),
                DocumentVersionModel.version_number == latest_version_number,
                search_vector.op("@@")(search_query),
            )
            .order_by(score.desc(), DocumentChunkModel.id.asc())
            .limit(limit)
        )
        result = await self._session.execute(statement)

        return tuple(self._to_search_result(row) for row in result.mappings().all())

    async def hybrid_search(
        self,
        *,
        organization_id: UUID,
        query: str,
        query_embedding: tuple[float, ...],
        limit: int,
    ) -> tuple[ChunkSearchResult, ...]:
        if limit < 1:
            raise ValueError("limit must be greater than or equal to 1")

        candidate_limit = limit * 2

        semantic_results = await self.semantic_search(
            organization_id=organization_id,
            query_embedding=query_embedding,
            limit=candidate_limit,
        )

        full_text_results = await self.full_text_search(
            organization_id=organization_id,
            query=query,
            limit=candidate_limit,
        )

        rrf_k = 60
        scores: dict[tuple[UUID, int], float] = {}
        results: dict[tuple[UUID, int], ChunkSearchResult] = {}

        for ranked_results in (semantic_results, full_text_results):
            for rank, result in enumerate(ranked_results, start=1):
                key = (result.document_version_id, result.chunk_index)

                scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
                results[key] = result

        ranked_keys = sorted(
            scores,
            key=lambda key: (
                -scores[key],
                key[0].int,
                key[1],
            ),
        )

        return tuple(
            ChunkSearchResult(
                chunk_id=results[key].chunk_id,
                document_id=results[key].document_id,
                document_version_id=results[key].document_version_id,
                chunk_index=results[key].chunk_index,
                content=results[key].content,
                start_char=results[key].start_char,
                end_char=results[key].end_char,
                page_numbers=results[key].page_numbers,
                score=scores[key],
            )
            for key in ranked_keys[:limit]
        )

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if limit < 1:
            raise ValueError("Search limit must be greater than zero")

    @staticmethod
    def _to_search_result(row: RowMapping) -> ChunkSearchResult:
        return ChunkSearchResult(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            document_version_id=row.document_version_id,
            chunk_index=row.chunk_index,
            content=row.content,
            start_char=row.start_char,
            end_char=row.end_char,
            page_numbers=tuple(row.page_numbers),
            score=float(row.score),
        )
