import hashlib
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select as sqlalchemy_select

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)
from knowflow.application.dto.embedding_provider_result import (
    EmbeddingProviderResult,
)
from knowflow.application.dto.llm_request import LLMRequest
from knowflow.application.dto.llm_response import LLMResponse
from knowflow.application.dto.rag_config import RAGConfig
from knowflow.application.dto.rag_query import RAGQuery
from knowflow.application.ports.llm_provider import LLMProvider
from knowflow.application.ports.metrics_recorder import MetricsRecorder
from knowflow.application.services.context_builder import ContextBuilder
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)
from knowflow.application.services.rag_prompt_builder import RAGPromptBuilder
from knowflow.application.services.rag_query_service import RAGQueryService
from knowflow.application.services.rag_token_budget_calculator import (
    RAGTokenBudgetCalculator,
)
from knowflow.application.services.retrieval_service import RetrievalService
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.database.models import (
    DocumentModel,
    DocumentVersionModel,
)
from knowflow.infrastructure.database.models.document_chunk import (
    DocumentChunkModel,
)
from knowflow.infrastructure.database.repositories.document_chunk_repository import (
    SqlAlchemyDocumentChunkRepository,
)
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from knowflow.infrastructure.llm.tiktoken_token_counter import (
    TiktokenTokenCounter,
)
from tests.integration.infrastructure.database.repositories.helpers import (
    create_document_version,
)


class FakeEmbeddingProvider:
    def __init__(self, embedding: Embedding) -> None:
        self._embedding = embedding

    async def embed_texts(
        self,
        *,
        texts: tuple[str, ...],
    ) -> EmbeddingProviderResult:
        return EmbeddingProviderResult(
            embeddings=tuple(self._embedding for _ in texts),
            provider="fake",
            model=self._embedding.model,
            input_tokens=len(texts) * 10,
        )


class FakeLLMProvider:
    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)

        allowed_ids_section = request.user_prompt.partition(
            "## Allowed evidence IDs\n"
        )[2]

        if not allowed_ids_section:
            raise AssertionError("Allowed evidence IDs section not found")

        evidence_ids_line = next(
            (line.strip() for line in allowed_ids_section.splitlines() if line.strip()),
            "",
        )

        evidence_ids = tuple(
            evidence_id.strip()
            for evidence_id in evidence_ids_line.split(",")
            if evidence_id.strip()
        )

        if not evidence_ids:
            raise AssertionError("No evidence IDs available")

        return LLMResponse(
            provider="fake",
            content="La política establece una retención de 30 días.",
            evidence_ids=(evidence_ids[0],),
            abstained=False,
            model=request.model,
            input_tokens=100,
            output_tokens=20,
            latency_ms=50,
        )


@pytest.fixture
async def rag_test_data(
    session_factory,
    tmp_path: Path,
) -> tuple[UUID, UUID, str, Embedding]:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    content = "La política de retención establece un periodo de 30 días."
    embedding = Embedding(
        vector=tuple([0.1] * 1536),
        model="test-model",
    )

    chunk = EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(1,),
        ),
        embedding=embedding,
    )

    async with session_factory() as session:
        repository = SqlAlchemyDocumentChunkRepository(session)

        await repository.create_many(
            document_version_id=version_id,
            organization_id=organization_id,
            chunks=(chunk,),
        )

        await session.commit()

    return organization_id, version_id, content, embedding


def build_rag_query_service(
    *,
    session_factory,
    embedding: Embedding,
    llm_provider: LLMProvider,
) -> RAGQueryService:
    token_counter = TiktokenTokenCounter()

    embedding_service = EmbeddingGenerationService(
        provider=FakeEmbeddingProvider(embedding),
    )

    retrieval_service = RetrievalService(
        uow=SqlAlchemyUnitOfWork(session_factory),
        embedding_service=embedding_service,
        metrics_recorder=cast(MetricsRecorder, AsyncMock()),
    )

    return RAGQueryService(
        retrieval_service=retrieval_service,
        token_budget_calculator=RAGTokenBudgetCalculator(
            token_counter=token_counter,
        ),
        context_builder=ContextBuilder(token_counter),
        prompt_builder=RAGPromptBuilder(),
        llm_provider=llm_provider,
        token_counter=token_counter,
        metrics_recorder=cast(MetricsRecorder, AsyncMock()),
    )


@pytest.mark.asyncio
async def test_rag_query_returns_answer_with_verifiable_citations(
    session_factory,
    rag_test_data: tuple[UUID, UUID, str, Embedding],
) -> None:
    organization_id, version_id, content, embedding = rag_test_data

    llm_provider = FakeLLMProvider()
    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=llm_provider,
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_id,
            query="¿Cuál es el periodo de retención?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is False
    assert response.answer == ("La política establece una retención de 30 días.")

    assert len(response.citations) == 1

    citation = response.citations[0]

    assert citation.evidence_id.startswith("ev_")
    assert citation.document_version_id == version_id
    assert citation.chunk_index == 0
    assert citation.content == content
    assert citation.page_numbers == (1,)
    assert citation.start_char == 0
    assert citation.end_char == len(content)

    async with session_factory() as session:
        persisted_chunk = await session.scalar(
            sqlalchemy_select(DocumentChunkModel).where(
                DocumentChunkModel.document_version_id == version_id,
                DocumentChunkModel.chunk_index == citation.chunk_index,
            )
        )

        persisted_version = await session.get(
            DocumentVersionModel,
            version_id,
        )

    assert persisted_chunk is not None
    assert persisted_version is not None

    assert citation.document_id == persisted_version.document_id
    assert citation.document_version_id == persisted_chunk.document_version_id
    assert citation.content == persisted_chunk.content
    assert citation.start_char == persisted_chunk.start_char
    assert citation.end_char == persisted_chunk.end_char
    assert citation.page_numbers == tuple(persisted_chunk.page_numbers)

    assert response.input_tokens == 100
    assert response.output_tokens == 20
    assert response.latency_ms == 50

    assert len(llm_provider.requests) == 1
    assert content in llm_provider.requests[0].user_prompt


@pytest.mark.asyncio
async def test_rag_query_does_not_retrieve_other_organization_evidence(
    session_factory,
    tmp_path: Path,
) -> None:
    organization_a, version_a = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization A",
    )
    organization_b, version_b = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
        organization_name="Organization B",
    )

    content_a = "La política de retención de Organization A establece 30 días."
    content_b = "La política de retención de Organization B establece 90 días."

    embedding = Embedding(
        vector=tuple([0.1] * 1536),
        model="test-model",
    )

    chunks = (
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content=content_a,
                chunk_index=0,
                start_char=0,
                end_char=len(content_a),
                page_numbers=(1,),
            ),
            embedding=embedding,
        ),
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content=content_b,
                chunk_index=0,
                start_char=0,
                end_char=len(content_b),
                page_numbers=(1,),
            ),
            embedding=embedding,
        ),
    )

    async with session_factory() as session:
        repository = SqlAlchemyDocumentChunkRepository(session)

        await repository.create_many(
            document_version_id=version_a,
            organization_id=organization_a,
            chunks=(chunks[0],),
        )
        await repository.create_many(
            document_version_id=version_b,
            organization_id=organization_b,
            chunks=(chunks[1],),
        )

        await session.commit()

    llm_provider = FakeLLMProvider()
    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=llm_provider,
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_a,
            query="¿Cuál es la política de retención?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is False
    assert len(response.citations) == 1

    citation = response.citations[0]

    assert citation.document_version_id == version_a
    assert citation.content == content_a
    assert citation.content != content_b

    assert content_a in llm_provider.requests[0].user_prompt
    assert content_b not in llm_provider.requests[0].user_prompt


@pytest.mark.asyncio
async def test_rag_query_abstains_when_no_evidence_is_found(
    session_factory,
    tmp_path: Path,
) -> None:
    organization_id, _ = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    embedding = Embedding(
        vector=tuple([0.1] * 1536),
        model="test-model",
    )

    llm_provider = FakeLLMProvider()
    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=llm_provider,
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_id,
            query="¿Cuál es la política de vacaciones?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is True
    assert response.citations == ()
    assert response.input_tokens == 0
    assert response.output_tokens == 0
    assert response.latency_ms == 0

    assert llm_provider.requests == []


@pytest.mark.asyncio
async def test_rag_query_respects_llm_abstention(
    session_factory,
    rag_test_data: tuple[UUID, UUID, str, Embedding],
) -> None:
    organization_id, _, _, embedding = rag_test_data

    class AbstainingLLMProvider:
        async def generate(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(
                provider="fake",
                content="La evidencia disponible no permite responder.",
                evidence_ids=(),
                abstained=True,
                model=request.model,
                input_tokens=100,
                output_tokens=15,
                latency_ms=40,
            )

    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=AbstainingLLMProvider(),
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_id,
            query="¿Cuál es el periodo de retención?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is True
    assert response.answer == ("La evidencia disponible no permite responder.")
    assert response.citations == ()
    assert response.input_tokens == 100
    assert response.output_tokens == 15
    assert response.latency_ms == 40


@pytest.mark.asyncio
async def test_rag_query_ignores_inactive_documents(
    session_factory,
    tmp_path: Path,
) -> None:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    content = "La política de retención establece un periodo de 30 días."
    embedding = Embedding(
        vector=tuple([0.1] * 1536),
        model="test-model",
    )

    chunk = EmbeddedDocumentChunk(
        chunk=DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(1,),
        ),
        embedding=embedding,
    )

    async with session_factory() as session:
        await SqlAlchemyDocumentChunkRepository(session).create_many(
            document_version_id=version_id,
            organization_id=organization_id,
            chunks=(chunk,),
        )

        document = await session.scalar(
            sqlalchemy_select(DocumentModel).where(
                DocumentModel.id
                == (
                    await session.get(
                        DocumentVersionModel,
                        version_id,
                    )
                ).document_id
            )
        )

        assert document is not None
        document.is_active = False
        await session.commit()

    llm_provider = FakeLLMProvider()
    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=llm_provider,
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_id,
            query="¿Cuál es el periodo de retención?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is True
    assert response.citations == ()
    assert llm_provider.requests == []


@pytest.mark.asyncio
async def test_rag_query_retrieves_only_latest_document_version(
    session_factory,
    rag_test_data: tuple[UUID, UUID, str, Embedding],
) -> None:
    organization_id, version_id, old_content, embedding = rag_test_data

    async with session_factory() as session:
        old_version = await session.get(
            DocumentVersionModel,
            version_id,
        )

        assert old_version is not None

        latest_version_id = uuid4()
        latest_content = (
            "La nueva política de retención establece un periodo de 90 días."
        )

        latest_version = DocumentVersionModel(
            id=latest_version_id,
            document_id=old_version.document_id,
            organization_id=organization_id,
            version_number=2,
            storage_key=f"test/{latest_version_id}",
            original_filename="document-v2.txt",
            content_type="text/plain",
            size_bytes=len(latest_content.encode()),
            checksum_sha256=hashlib.sha256(latest_content.encode()).hexdigest(),
            created_by=old_version.created_by,
        )

        session.add(latest_version)
        await session.flush()

        latest_chunk = EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content=latest_content,
                chunk_index=0,
                start_char=0,
                end_char=len(latest_content),
                page_numbers=(1,),
            ),
            embedding=embedding,
        )

        await SqlAlchemyDocumentChunkRepository(session).create_many(
            document_version_id=latest_version_id,
            organization_id=organization_id,
            chunks=(latest_chunk,),
        )

        await session.commit()

    llm_provider = FakeLLMProvider()
    service = build_rag_query_service(
        session_factory=session_factory,
        embedding=embedding,
        llm_provider=llm_provider,
    )

    response = await service.execute(
        query=RAGQuery(
            organization_id=organization_id,
            query="¿Cuál es el periodo de retención?",
        ),
        config=RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0,
            retrieval_limit=10,
        ),
    )

    assert response.abstained is False
    assert len(response.citations) == 1

    citation = response.citations[0]

    assert citation.document_version_id == latest_version_id
    assert citation.content == latest_content
    assert citation.content != old_content
