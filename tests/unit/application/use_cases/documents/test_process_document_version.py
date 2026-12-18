from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.dto.embedding_generation_result import (
    EmbeddingGenerationResult,
)
from knowflow.application.dto.process_document_version_command import (
    ProcessDocumentVersionCommand,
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
from knowflow.application.use_cases.documents.process_document_version import (
    ProcessDocumentVersion,
)
from knowflow.domain.exceptions import EntityNotFoundError


class FakeUnitOfWork:
    def __init__(self, *, document=None, version=None):
        self.documents: Any = SimpleNamespace(
            get_by_id=AsyncMock(return_value=document)
        )
        self.document_versions: Any = SimpleNamespace(
            get_by_id=AsyncMock(return_value=version)
        )
        self.document_chunks: Any = SimpleNamespace(
            delete_by_version=AsyncMock(),
            create_many=AsyncMock(),
        )
        self.entered = False
        self.committed = False
        self.rolled_back = False

    async def __aenter__(self):
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.rolled_back = True
        return False

    async def commit(self):
        self.committed = True


class FakeStorage:
    async def open(self, storage_key):
        return b"document content"


class FakeProcessingService:
    async def process(self, **kwargs):
        return SimpleNamespace()


class FakeChunkingService:
    def __init__(self, chunks):
        self.chunks = chunks

    def chunk(self, document):
        return self.chunks


class FakeEmbeddingService:
    def __init__(self, embeddings=None, error=None):
        self.embeddings = embeddings or ()
        self.error = error

    async def generate(self, *, texts):
        if self.error:
            raise self.error

        return EmbeddingGenerationResult(
            embeddings=self.embeddings,
            provider="openai" if self.embeddings else None,
            model="text-embedding-3-small" if self.embeddings else None,
            input_tokens=100 if self.embeddings else 0,
        )


@pytest.fixture
def identifiers():
    return {
        "organization_id": uuid4(),
        "document_id": uuid4(),
        "version_id": uuid4(),
    }


def create_use_case(
    identifiers,
    *,
    document=None,
    version=None,
    chunks=None,
    embeddings=("embedding-1",),
    embedding_error=None,
):
    if chunks is None:
        chunks = (SimpleNamespace(content="chunk content"),)
    organization_id = identifiers["organization_id"]
    document_id = identifiers["document_id"]
    version_id = identifiers["version_id"]

    if document is None:
        document = SimpleNamespace(
            id=document_id,
            organization_id=organization_id,
            is_active=True,
        )

    if version is None:
        version = SimpleNamespace(
            id=version_id,
            document_id=document_id,
            organization_id=organization_id,
            storage_key="documents/test.pdf",
            original_filename="test.pdf",
            content_type="application/pdf",
        )

    read_uow = FakeUnitOfWork(document=document, version=version)
    write_uow = FakeUnitOfWork()
    metrics_recorder = AsyncMock()

    use_case = ProcessDocumentVersion(
        read_uow=cast(UnitOfWork, read_uow),
        write_uow=cast(UnitOfWork, write_uow),
        storage=cast(DocumentStorage, FakeStorage()),
        processing_service=cast(
            DocumentProcessingService,
            FakeProcessingService(),
        ),
        chunking_service=cast(
            DocumentChunkingService,
            FakeChunkingService(chunks),
        ),
        embedding_service=cast(
            EmbeddingGenerationService,
            FakeEmbeddingService(
                embeddings=embeddings,
                error=embedding_error,
            ),
        ),
        metrics_recorder=cast(MetricsRecorder, metrics_recorder),
    )

    command = ProcessDocumentVersionCommand(
        organization_id=organization_id,
        document_id=document_id,
        document_version_id=version_id,
    )

    return use_case, command, read_uow, write_uow


@pytest.fixture(autouse=True)
def patch_embedded_chunk(monkeypatch):
    monkeypatch.setattr(
        "knowflow.application.use_cases.documents.process_document_version."
        "EmbeddedDocumentChunk",
        lambda *, chunk, embedding: (chunk, embedding),
    )


@pytest.mark.asyncio
async def test_process_document_version_success(identifiers):
    use_case, command, read_uow, write_uow = create_use_case(identifiers)

    result = await use_case.execute(command)

    assert result.document_id == command.document_id
    assert result.document_version_id == command.document_version_id
    assert result.chunks_created == 1

    read_uow.documents.get_by_id.assert_awaited_once()
    read_uow.document_versions.get_by_id.assert_awaited_once()

    write_uow.document_chunks.delete_by_version.assert_awaited_once()
    write_uow.document_chunks.create_many.assert_awaited_once()
    assert write_uow.committed is True


@pytest.mark.asyncio
async def test_process_document_version_document_not_found(identifiers):

    use_case, command, read_uow, write_uow = create_use_case(identifiers)
    read_uow.documents.get_by_id.return_value = None
    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    assert write_uow.entered is False


@pytest.mark.asyncio
async def test_process_document_version_version_not_found(identifiers):
    use_case, command, read_uow, write_uow = create_use_case(identifiers)
    read_uow.document_versions.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    assert write_uow.entered is False


@pytest.mark.asyncio
async def test_process_document_version_version_belongs_to_another_document(
    identifiers,
):
    wrong_version = SimpleNamespace(
        id=identifiers["version_id"],
        document_id=uuid4(),
        organization_id=identifiers["organization_id"],
        storage_key="documents/test.pdf",
        original_filename="test.pdf",
        content_type="application/pdf",
    )

    use_case, command, _, write_uow = create_use_case(
        identifiers,
        version=wrong_version,
    )

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    assert write_uow.entered is False


@pytest.mark.asyncio
async def test_process_document_version_inactive_document(identifiers):
    inactive_document = SimpleNamespace(
        id=identifiers["document_id"],
        organization_id=identifiers["organization_id"],
        is_active=False,
    )

    use_case, command, _, write_uow = create_use_case(
        identifiers,
        document=inactive_document,
    )

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    assert write_uow.entered is False


@pytest.mark.asyncio
async def test_embedding_failure_does_not_replace_existing_chunks(identifiers):
    use_case, command, _, write_uow = create_use_case(
        identifiers,
        embedding_error=RuntimeError("Embedding provider unavailable"),
    )

    with pytest.raises(RuntimeError, match="Embedding provider unavailable"):
        await use_case.execute(command)

    assert write_uow.entered is False
    write_uow.document_chunks.delete_by_version.assert_not_awaited()
    write_uow.document_chunks.create_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_chunks_delete_previous_chunks(identifiers):
    use_case, command, _, write_uow = create_use_case(
        identifiers,
        chunks=(),
        embeddings=(),
    )

    result = await use_case.execute(command)

    assert result.chunks_created == 0
    write_uow.document_chunks.delete_by_version.assert_awaited_once()
    write_uow.document_chunks.create_many.assert_awaited_once()
    assert write_uow.committed is True


@pytest.mark.asyncio
async def test_embedding_success_records_metrics(identifiers):
    use_case, command, _, _ = create_use_case(identifiers)

    metrics_recorder = cast(AsyncMock, use_case._metrics_recorder)

    await use_case.execute(command)

    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == command.organization_id
    assert metric.operation == "embedding"
    assert metric.provider == "openai"
    assert metric.model == "text-embedding-3-small"
    assert metric.input_tokens == 100
    assert metric.output_tokens == 0
    assert metric.status == "success"
    assert metric.error_type is None
    assert metric.latency_ms >= 0


@pytest.mark.asyncio
async def test_embedding_failure_records_metrics(identifiers):
    use_case, command, _, _ = create_use_case(
        identifiers,
        embedding_error=RuntimeError("Embedding provider unavailable"),
    )

    metrics_recorder = cast(AsyncMock, use_case._metrics_recorder)

    with pytest.raises(RuntimeError, match="Embedding provider unavailable"):
        await use_case.execute(command)

    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == command.organization_id
    assert metric.operation == "embedding"
    assert metric.provider is None
    assert metric.model is None
    assert metric.status == "error"
    assert metric.error_type == "RuntimeError"
    assert metric.latency_ms >= 0
