from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.database.models import DocumentChunkModel


class SqlAlchemyDocumentChunkRepository:
    _EMBEDDING_DIMENSIONS = 1536

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_many(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
        chunks: tuple[EmbeddedDocumentChunk, ...],
    ) -> None:
        if not chunks:
            return

        models: list[DocumentChunkModel] = []

        for item in chunks:
            if item.embedding.dimensions != self._EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Embedding must have {self._EMBEDDING_DIMENSIONS} dimensions"
                )

            models.append(
                DocumentChunkModel(
                    document_version_id=document_version_id,
                    organization_id=organization_id,
                    chunk_index=item.chunk.chunk_index,
                    content=item.chunk.content,
                    start_char=item.chunk.start_char,
                    end_char=item.chunk.end_char,
                    page_numbers=list(item.chunk.page_numbers),
                    embedding=list(item.embedding.vector),
                    embedding_model=item.embedding.model,
                )
            )

        self._session.add_all(models)

    async def list_by_version(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
    ) -> tuple[EmbeddedDocumentChunk, ...]:
        statement = (
            select(DocumentChunkModel)
            .where(
                DocumentChunkModel.document_version_id == document_version_id,
                DocumentChunkModel.organization_id == organization_id,
            )
            .order_by(DocumentChunkModel.chunk_index)
        )

        result = await self._session.execute(statement)
        models = result.scalars().all()

        return tuple(self._to_domain(model) for model in models)

    async def delete_by_version(
        self,
        *,
        document_version_id: UUID,
        organization_id: UUID,
    ) -> None:
        statement = delete(DocumentChunkModel).where(
            DocumentChunkModel.document_version_id == document_version_id,
            DocumentChunkModel.organization_id == organization_id,
        )

        await self._session.execute(statement)

    @staticmethod
    def _to_domain(model: DocumentChunkModel) -> EmbeddedDocumentChunk:
        if model.embedding is None or model.embedding_model is None:
            raise ValueError(f"Chunk {model.id} does not have an embedding")

        chunk = DocumentChunk(
            content=model.content,
            chunk_index=model.chunk_index,
            start_char=model.start_char,
            end_char=model.end_char,
            page_numbers=tuple(model.page_numbers),
        )

        embedding = Embedding(
            vector=tuple(float(value) for value in model.embedding),
            model=model.embedding_model,
        )

        return EmbeddedDocumentChunk(
            chunk=chunk,
            embedding=embedding,
        )
