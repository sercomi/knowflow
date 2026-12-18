from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from knowflow.application.dto.built_context import BuiltContext
from knowflow.application.dto.citation import Citation
from knowflow.application.dto.context_evidence import ContextEvidence
from knowflow.application.dto.llm_response import LLMResponse
from knowflow.application.dto.rag_config import RAGConfig
from knowflow.application.dto.rag_query import RAGQuery
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.exceptions.no_evidence_fits_token_budget import (
    NoEvidenceFitsTokenBudget,
)
from knowflow.application.services.rag_query_service import RAGQueryService


@pytest.fixture
def retrieved_contexts() -> tuple[RetrievedContext, ...]:
    return (
        RetrievedContext(
            evidence_id="ev_001",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=0,
            content="KnowFlow is a document management platform.",
            page_numbers=(1,),
            start_char=0,
            end_char=100,
            score=0.95,
        ),
        RetrievedContext(
            evidence_id="ev_002",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=uuid4(),
            chunk_index=1,
            content="KnowFlow uses retrieval augmented generation.",
            page_numbers=(2,),
            start_char=100,
            end_char=200,
            score=0.85,
        ),
    )


@pytest.fixture
def rag_query() -> RAGQuery:
    return RAGQuery(
        organization_id=uuid4(),
        query="What is KnowFlow?",
    )


@pytest.fixture
def rag_config() -> RAGConfig:
    return RAGConfig(
        model="gpt-4.1-mini",
        model_context_window=128000,
        max_context_tokens=6000,
        max_output_tokens=2000,
        temperature=0.0,
        retrieval_limit=10,
    )


@pytest.fixture
def service_dependencies(
    retrieved_contexts: tuple[RetrievedContext, ...],
) -> dict:
    retrieval_service = Mock()
    retrieval_service.retrieve = AsyncMock(return_value=retrieved_contexts)

    token_budget_calculator = Mock()
    token_budget_calculator.calculate.return_value = 5000

    context_builder = Mock()
    context_builder.build.return_value = BuiltContext(
        content=(
            "[ev_001]\nKnowFlow is a document management platform.\n\n"
            "[ev_002]\nKnowFlow uses retrieval augmented generation."
        ),
        evidences=tuple(
            ContextEvidence(
                evidence_id=context.evidence_id,
                context=context,
            )
            for context in retrieved_contexts
        ),
        token_count=30,
    )

    prompt_builder = Mock()
    prompt_builder.build_system_prompt.return_value = "System instructions"
    prompt_builder.get_user_prompt_template.return_value = (
        "Question: {query}\nEvidence: {context}\nAllowed IDs: {evidence_ids}"
    )
    prompt_builder.build_user_prompt.return_value = (
        "Question: What is KnowFlow?\n"
        "Evidence: KnowFlow is a document management platform.\n"
        "Allowed IDs: ev_001, ev_002"
    )

    llm_provider = Mock()
    llm_provider.generate = AsyncMock(
        return_value=LLMResponse(
            provider="fake",
            content="KnowFlow is a document management platform.",
            evidence_ids=("ev_001",),
            abstained=False,
            model="gpt-4.1-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=250,
        )
    )

    token_counter = Mock()
    token_counter.count_tokens.return_value = 100

    metrics_recorder = AsyncMock()

    return {
        "retrieval_service": retrieval_service,
        "token_budget_calculator": token_budget_calculator,
        "context_builder": context_builder,
        "prompt_builder": prompt_builder,
        "llm_provider": llm_provider,
        "token_counter": token_counter,
        "metrics_recorder": metrics_recorder,
    }


@pytest.fixture
def rag_query_service(service_dependencies: dict) -> RAGQueryService:
    return RAGQueryService(**service_dependencies)


@pytest.mark.asyncio
async def test_execute_returns_rag_response(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
    retrieved_contexts: tuple[RetrievedContext, ...],
) -> None:
    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.answer == "KnowFlow is a document management platform."
    assert result.abstained is False
    assert result.input_tokens == 100
    assert result.output_tokens == 20
    assert result.latency_ms == 250
    assert len(result.citations) == 1
    assert result.citations[0] == Citation(
        evidence_id="ev_001",
        document_id=retrieved_contexts[0].document_id,
        document_version_id=retrieved_contexts[0].document_version_id,
        chunk_id=retrieved_contexts[0].chunk_id,
        chunk_index=0,
        content=retrieved_contexts[0].content,
        page_numbers=(1,),
        start_char=0,
        end_char=100,
    )
    assert result.evaluation_contexts == (
        "KnowFlow is a document management platform.",
        "KnowFlow uses retrieval augmented generation.",
    )

    service_dependencies["retrieval_service"].retrieve.assert_awaited_once()
    service_dependencies["llm_provider"].generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_passes_organization_to_retrieval(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    await rag_query_service.execute(query=rag_query, config=rag_config)

    service_dependencies["retrieval_service"].retrieve.assert_awaited_once_with(
        organization_id=rag_query.organization_id,
        query=rag_query.query,
        limit=rag_config.retrieval_limit,
    )


@pytest.mark.asyncio
async def test_execute_abstains_when_no_contexts_are_found(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["retrieval_service"].retrieve.return_value = ()

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is True
    assert result.citations == ()
    assert result.input_tokens == 0
    assert result.evaluation_contexts == ()
    service_dependencies["llm_provider"].generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_abstains_when_no_evidence_fits(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies[
        "context_builder"
    ].build.side_effect = NoEvidenceFitsTokenBudget()

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is True
    assert result.citations == ()
    assert result.evaluation_contexts == ()
    service_dependencies["llm_provider"].generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_ignores_unknown_evidence_ids(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["llm_provider"].generate.return_value = LLMResponse(
        provider="fake",
        content="Some answer.",
        evidence_ids=("ev_001", "unknown_evidence"),
        abstained=False,
        model="gpt-4.1-mini",
        input_tokens=100,
        output_tokens=20,
        latency_ms=250,
    )

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert [citation.evidence_id for citation in result.citations] == ["ev_001"]


@pytest.mark.asyncio
async def test_execute_reduces_context_when_prompt_exceeds_context_window(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    token_counter = service_dependencies["token_counter"]
    token_counter.count_tokens.side_effect = [
        130000,  # Primer prompt completo: excede la ventana
        100,  # Segundo prompt completo: cabe
    ]

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is False
    assert result.answer == "KnowFlow is a document management platform."
    assert service_dependencies["context_builder"].build.call_count == 2
    service_dependencies["llm_provider"].generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_propagates_retrieval_errors(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["retrieval_service"].retrieve.side_effect = RuntimeError(
        "Retrieval failed"
    )

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        await rag_query_service.execute(
            query=rag_query,
            config=rag_config,
        )


@pytest.mark.asyncio
async def test_execute_propagates_llm_errors(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["llm_provider"].generate.side_effect = RuntimeError(
        "LLM unavailable"
    )

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        await rag_query_service.execute(
            query=rag_query,
            config=rag_config,
        )

    metrics_recorder = service_dependencies["metrics_recorder"]
    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == rag_query.organization_id
    assert metric.operation == "rag_generation"
    assert metric.provider is None
    assert metric.model is None
    assert metric.input_tokens == 0
    assert metric.output_tokens == 0
    assert metric.status == "error"
    assert metric.error_type == "RuntimeError"
    assert metric.latency_ms >= 0


@pytest.mark.asyncio
async def test_execute_abstains_when_llm_returns_no_evidence_ids(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["llm_provider"].generate.return_value = LLMResponse(
        provider="fake",
        content="An unsupported answer.",
        evidence_ids=(),
        abstained=False,
        model="gpt-4.1-mini",
        input_tokens=100,
        output_tokens=20,
        latency_ms=250,
    )

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is True
    assert result.citations == ()
    assert result.input_tokens == 100
    assert result.evaluation_contexts == ()
    service_dependencies["llm_provider"].generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_abstains_when_llm_explicitly_abstains(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["llm_provider"].generate.return_value = LLMResponse(
        provider="fake",
        content="The available evidence is insufficient to answer this question.",
        evidence_ids=("ev_001",),
        abstained=True,
        model="gpt-4.1-mini",
        input_tokens=100,
        output_tokens=20,
        latency_ms=250,
    )

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is True
    assert result.citations == ()
    assert result.answer == (
        "The available evidence is insufficient to answer this question."
    )
    assert result.input_tokens == 100
    assert result.output_tokens == 20
    assert result.latency_ms == 250
    assert result.evaluation_contexts == ()
    service_dependencies["llm_provider"].generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_abstains_when_all_evidence_ids_are_unknown(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    service_dependencies["llm_provider"].generate.return_value = LLMResponse(
        content="An unsupported answer.",
        provider="fake",
        evidence_ids=("unknown_1", "unknown_2"),
        abstained=False,
        model="gpt-4.1-mini",
        input_tokens=100,
        output_tokens=20,
        latency_ms=250,
    )

    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
    )

    assert result.abstained is True
    assert result.citations == ()
    assert result.evaluation_contexts == ()


@pytest.mark.asyncio
async def test_execute_records_rag_generation_metrics(
    rag_query_service,
    rag_query,
    rag_config,
    service_dependencies,
):
    await rag_query_service.execute(query=rag_query, config=rag_config)

    metrics_recorder = service_dependencies["metrics_recorder"]
    metrics_recorder.record.assert_awaited_once()

    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == rag_query.organization_id
    assert metric.operation == "rag_generation"
    assert metric.provider == "fake"
    assert metric.model == "gpt-4.1-mini"
    assert metric.input_tokens > 0
    assert metric.output_tokens > 0
    assert metric.latency_ms >= 0
    assert metric.status == "success"
    assert metric.error_type is None


@pytest.mark.asyncio
async def test_execute_reuses_provided_contexts(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
    retrieved_contexts: tuple[RetrievedContext, ...],
) -> None:
    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
        contexts=retrieved_contexts,
    )

    service_dependencies["retrieval_service"].retrieve.assert_not_awaited()
    service_dependencies["context_builder"].build.assert_called_once_with(
        contexts=retrieved_contexts,
        model=rag_config.model,
        max_tokens=5000,
    )
    service_dependencies["llm_provider"].generate.assert_awaited_once()

    assert result.abstained is False
    assert result.citations[0].chunk_id == retrieved_contexts[0].chunk_id
    assert result.evaluation_contexts == (
        "KnowFlow is a document management platform.",
        "KnowFlow uses retrieval augmented generation.",
    )


@pytest.mark.asyncio
async def test_execute_with_empty_contexts_abstains_without_retrieval_or_llm(
    rag_query_service: RAGQueryService,
    rag_query: RAGQuery,
    rag_config: RAGConfig,
    service_dependencies: dict,
) -> None:
    result = await rag_query_service.execute(
        query=rag_query,
        config=rag_config,
        contexts=(),
    )

    service_dependencies["retrieval_service"].retrieve.assert_not_awaited()
    service_dependencies["llm_provider"].generate.assert_not_awaited()

    assert result.abstained is True
    assert result.citations == ()
