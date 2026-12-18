from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID

from knowflow.application.dto.embedded_document_chunk import EmbeddedDocumentChunk
from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.dto.process_document_version_command import (
    ProcessDocumentVersionCommand,
)
from knowflow.application.dto.process_document_version_result import (
    ProcessDocumentVersionResult,
)
from knowflow.application.ports.document_storage import DocumentStorage
from knowflow.application.ports.metrics_recorder import MetricsRecorder
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.application.services.document_chunking_service import (
    DocumentChunkingService,
)
from knowflow.application.services.document_processing_service import (
    DocumentProcessingService,
)
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)
from knowflow.domain.exceptions import EntityNotFoundError


class ProcessDocumentVersion:
    def __init__(
        self,
        *,
        read_uow: UnitOfWork,
        write_uow: UnitOfWork,
        storage: DocumentStorage,
        processing_service: DocumentProcessingService,
        chunking_service: DocumentChunkingService,
        embedding_service: EmbeddingGenerationService,
        metrics_recorder: MetricsRecorder,
    ) -> None:
        self._read_uow = read_uow
        self._write_uow = write_uow
        self._storage = storage
        self._processing_service = processing_service
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._metrics_recorder = metrics_recorder

    async def execute(
        self,
        command: ProcessDocumentVersionCommand,
    ) -> ProcessDocumentVersionResult:
        storage_key, filename, content_type = await self._get_document_version(command)

        embedded_chunks = await self._process_content(
            organization_id=command.organization_id,
            storage_key=storage_key,
            filename=filename,
            content_type=content_type,
        )

        async with self._write_uow:
            await self._write_uow.document_chunks.delete_by_version(
                document_version_id=command.document_version_id,
                organization_id=command.organization_id,
            )
            await self._write_uow.document_chunks.create_many(
                document_version_id=command.document_version_id,
                organization_id=command.organization_id,
                chunks=embedded_chunks,
            )
            await self._write_uow.commit()

        return ProcessDocumentVersionResult(
            document_id=command.document_id,
            document_version_id=command.document_version_id,
            chunks_created=len(embedded_chunks),
        )

    async def _get_document_version(
        self,
        command: ProcessDocumentVersionCommand,
    ) -> tuple[str, str, str]:
        async with self._read_uow:
            document = await self._read_uow.documents.get_by_id(
                command.document_id,
                command.organization_id,
            )

            if document is None:
                raise EntityNotFoundError("Document not found")

            version = await self._read_uow.document_versions.get_by_id(
                command.document_version_id,
                command.organization_id,
            )

            if (
                version is None
                or version.document_id != document.id
                or version.organization_id != document.organization_id
            ):
                raise EntityNotFoundError("Document version not found")

            if not document.is_active:
                raise EntityNotFoundError("Document not found")

            return (
                version.storage_key,
                version.original_filename,
                version.content_type,
            )

    async def _process_content(
        self,
        *,
        organization_id: UUID,
        storage_key: str,
        filename: str,
        content_type: str,
    ) -> tuple[EmbeddedDocumentChunk, ...]:
        content = await self._storage.open(storage_key)

        extracted_document = await self._processing_service.process(
            content=content,
            filename=filename,
            content_type=content_type,
        )

        chunks = self._chunking_service.chunk(extracted_document)

        if not chunks:
            return ()

        started_at = perf_counter()

        try:
            embedding_result = await self._embedding_service.generate(
                texts=tuple(chunk.content for chunk in chunks),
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

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts do not match")

        return tuple(
            EmbeddedDocumentChunk(chunk=chunk, embedding=embedding)
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        )
