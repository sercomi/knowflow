from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.dto.chunk_search_result import ChunkSearchResult
from knowflow.application.dto.embedding_generation_result import (
    EmbeddingGenerationResult,
)
from knowflow.application.services.retrieval_service import RetrievalService
from knowflow.domain.value_objects.embedding import Embedding


@pytest.fixture
def organization_id():
    return uuid4()


@pytest.fixture
def embedding():
    return Embedding(
        vector=(0.1, 0.2, 0.3),
        model="text-embedding-3-small",
    )


@pytest.fixture
def search_result():
    return ChunkSearchResult(
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="KnowFlow utiliza una arquitectura modular.",
        start_char=0,
        end_char=44,
        page_numbers=(1,),
        score=0.95,
    )


@pytest.fixture
def embedding_service(embedding):
    service = AsyncMock()
    service.generate.return_value = EmbeddingGenerationResult(
        embeddings=(embedding,),
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=10,
    )
    return service


@pytest.fixture
def repository(search_result):
    repo = AsyncMock()
    repo.hybrid_search.return_value = (search_result,)
    return repo


@pytest.fixture
def uow(repository):
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.chunk_search = repository
    return unit_of_work


@pytest.fixture
def retrieval_service(uow, embedding_service, metrics_recorder):
    return RetrievalService(
        uow=uow,
        embedding_service=embedding_service,
        metrics_recorder=metrics_recorder,
    )


@pytest.fixture
def metrics_recorder():
    return AsyncMock()


@pytest.mark.asyncio
async def test_retrieve_returns_contexts(
    retrieval_service,
    repository,
    embedding_service,
    organization_id,
    search_result,
    embedding,
):
    contexts = await retrieval_service.retrieve(
        organization_id=organization_id,
        query="¿Cómo está diseñada KnowFlow?",
        limit=10,
    )

    assert len(contexts) == 1

    context = contexts[0]

    assert context.document_id == search_result.document_id
    assert context.document_version_id == search_result.document_version_id
    assert context.chunk_id == search_result.chunk_id
    assert context.chunk_index == search_result.chunk_index
    assert context.content == search_result.content
    assert context.page_numbers == search_result.page_numbers
    assert context.score == search_result.score
    assert context.evidence_id.startswith("ev_")

    embedding_service.generate.assert_awaited_once_with(
        texts=("¿Cómo está diseñada KnowFlow?",),
    )

    repository.hybrid_search.assert_awaited_once_with(
        organization_id=organization_id,
        query="¿Cómo está diseñada KnowFlow?",
        query_embedding=embedding.vector,
        limit=10,
    )


@pytest.mark.asyncio
async def test_retrieve_returns_empty_tuple_when_no_results(
    retrieval_service,
    repository,
    organization_id,
):
    repository.hybrid_search.return_value = ()

    contexts = await retrieval_service.retrieve(
        organization_id=organization_id,
        query="Pregunta sin resultados",
        limit=10,
    )

    assert contexts == ()


@pytest.mark.asyncio
async def test_retrieve_rejects_empty_query(
    retrieval_service,
    embedding_service,
    organization_id,
):
    with pytest.raises(ValueError, match="query must not be empty"):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query=" ",
            limit=10,
        )

    embedding_service.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_rejects_invalid_limit(
    retrieval_service,
    embedding_service,
    organization_id,
):
    with pytest.raises(
        ValueError,
        match="limit must be greater than or equal to 1",
    ):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query="Pregunta válida",
            limit=0,
        )

    embedding_service.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_rejects_unexpected_embedding_count(
    retrieval_service,
    embedding_service,
    repository,
    organization_id,
):
    embedding_service.generate.return_value = EmbeddingGenerationResult(
        embeddings=(),
        provider=None,
        model=None,
        input_tokens=0,
    )

    with pytest.raises(
        ValueError,
        match="Expected exactly one query embedding",
    ):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query="Pregunta válida",
            limit=10,
        )

    repository.hybrid_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_propagates_embedding_errors(
    retrieval_service,
    embedding_service,
    repository,
    organization_id,
):
    embedding_service.generate.side_effect = RuntimeError(
        "Embedding provider unavailable"
    )

    with pytest.raises(RuntimeError, match="Embedding provider unavailable"):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query="Pregunta válida",
            limit=10,
        )

    repository.hybrid_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_retrieve_propagates_repository_errors(
    retrieval_service,
    repository,
    organization_id,
):
    repository.hybrid_search.side_effect = RuntimeError("Database unavailable")

    with pytest.raises(RuntimeError, match="Database unavailable"):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query="Pregunta válida",
            limit=10,
        )


@pytest.mark.asyncio
async def test_retrieve_records_embedding_metrics(
    retrieval_service,
    metrics_recorder,
    organization_id,
):
    await retrieval_service.retrieve(
        organization_id=organization_id,
        query="Pregunta válida",
        limit=10,
    )

    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == organization_id
    assert metric.operation == "embedding"
    assert metric.provider == "openai"
    assert metric.model == "text-embedding-3-small"
    assert metric.input_tokens == 10
    assert metric.output_tokens == 0
    assert metric.status == "success"
    assert metric.error_type is None
    assert metric.latency_ms >= 0


@pytest.mark.asyncio
async def test_retrieve_records_embedding_error(
    retrieval_service,
    embedding_service,
    metrics_recorder,
    repository,
    organization_id,
):
    embedding_service.generate.side_effect = RuntimeError(
        "Embedding provider unavailable"
    )

    with pytest.raises(RuntimeError, match="Embedding provider unavailable"):
        await retrieval_service.retrieve(
            organization_id=organization_id,
            query="Pregunta válida",
            limit=10,
        )

    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == organization_id
    assert metric.operation == "embedding"
    assert metric.provider is None
    assert metric.model is None
    assert metric.status == "error"
    assert metric.error_type == "RuntimeError"
    assert metric.latency_ms >= 0

    repository.hybrid_search.assert_not_awaited()
