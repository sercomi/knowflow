from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID, uuid4

from knowflow.application.dto.chunk_search_result import ChunkSearchResult
from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.ports.metrics_recorder import MetricsRecorder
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
        metrics_recorder: MetricsRecorder,
    ) -> None:
        self._uow = uow
        self._embedding_service = embedding_service
        self._metrics_recorder = metrics_recorder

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

        started_at = perf_counter()

        try:
            embedding_result = await self._embedding_service.generate(
                texts=(query,),
            )
        except Exception as exc:
            await self._metrics_recorder.record(
                OperationMetric(
                    organization_id=organization_id,
                    operation="embedding",
                    provider=None,
                    model=None,
                    latency_ms=int((perf_counter() - started_at) * 1000),
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost=None,
                    status="error",
                    error_type=type(exc).__name__,
                    created_at=datetime.now(UTC),
                )
            )
            raise

        await self._metrics_recorder.record(
            OperationMetric(
                organization_id=organization_id,
                operation="embedding",
                provider=embedding_result.provider,
                model=embedding_result.model,
                latency_ms=int((perf_counter() - started_at) * 1000),
                input_tokens=embedding_result.input_tokens,
                output_tokens=0,
                estimated_cost=None,
                status="success",
                error_type=None,
                created_at=datetime.now(UTC),
            )
        )

        embeddings = embedding_result.embeddings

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
                chunk_id=result.chunk_id,
                chunk_index=result.chunk_index,
                content=result.content,
                page_numbers=result.page_numbers,
                start_char=result.start_char,
                end_char=result.end_char,
                score=result.score,
            )
            for result in results
        )
