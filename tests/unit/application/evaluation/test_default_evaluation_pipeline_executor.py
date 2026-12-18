from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from knowflow.application.dto.rag_response import RAGResponse
from knowflow.application.dto.retrieved_context import RetrievedContext
from knowflow.application.evaluation.default_evaluation_pipeline_executor import (
    DefaultEvaluationPipelineExecutor,
)
from knowflow.application.evaluation.rag_config_mapper import RAGConfigMapper
from knowflow.application.evaluation.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
)
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)


@pytest.mark.asyncio
async def test_execute_full_mode_reuses_retrieved_contexts():
    organization_id = uuid4()
    chunk_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
        relevant_chunks={chunk_id: 3},
    )

    context = RetrievedContext(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=chunk_id,
        chunk_index=0,
        content="KnowFlow processes documents and answers questions.",
        page_numbers=(1,),
        start_char=0,
        end_char=54,
        score=0.95,
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = (context,)

    rag_response = RAGResponse(
        answer="KnowFlow processes documents.",
        citations=(),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
        evaluation_contexts=(context.content,),
    )

    rag_query_service = AsyncMock()
    rag_query_service.execute.return_value = rag_response

    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    retrieval_evaluator.evaluate.return_value = SimpleNamespace(
        recall=1.0,
        precision=0.2,
        mrr=1.0,
        ndcg=1.0,
    )

    answer_evaluator = AsyncMock()
    answer_evaluator.evaluate.return_value = SimpleNamespace(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.75,
    )

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    result = await executor.execute(
        organization_id=organization_id,
        case=case,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    retrieval_service.retrieve.assert_awaited_once_with(
        organization_id=organization_id,
        query=case.query,
        limit=5,
    )

    rag_query_service.execute.assert_awaited_once()
    rag_call = rag_query_service.execute.await_args.kwargs
    assert rag_call["contexts"] == (context,)

    retrieval_evaluator.evaluate.assert_called_once()
    answer_evaluator.evaluate.assert_awaited_once()

    assert result.retrieval_metrics is not None
    assert result.retrieval_metrics.recall == 1.0
    assert result.answer_metrics is not None
    assert result.answer_metrics.faithfulness == 0.9


@pytest.mark.asyncio
async def test_execute_retrieval_only_skips_answer_evaluation():
    organization_id = uuid4()
    chunk_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
        relevant_chunks={chunk_id: 3},
    )

    context = RetrievedContext(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=chunk_id,
        chunk_index=0,
        content="KnowFlow processes documents.",
        page_numbers=(1,),
        start_char=0,
        end_char=30,
        score=0.95,
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = (context,)

    rag_query_service = AsyncMock()
    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    retrieval_evaluator.evaluate.return_value = SimpleNamespace(
        recall=1.0,
        precision=0.2,
        mrr=1.0,
        ndcg=1.0,
    )
    answer_evaluator = AsyncMock()

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    result = await executor.execute(
        organization_id=organization_id,
        case=case,
        mode=EvaluationRunMode.RETRIEVAL_ONLY,
        config=config,
    )

    retrieval_evaluator.evaluate.assert_called_once()
    rag_query_service.execute.assert_not_awaited()
    answer_evaluator.evaluate.assert_not_awaited()

    assert result.retrieval_metrics is not None
    assert result.answer_metrics is None


@pytest.mark.asyncio
async def test_execute_answer_only_skips_retrieval_evaluation():
    organization_id = uuid4()
    chunk_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
        expected_citations=frozenset({chunk_id}),
    )

    context = RetrievedContext(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=chunk_id,
        chunk_index=0,
        content="KnowFlow processes documents.",
        page_numbers=(1,),
        start_char=0,
        end_char=30,
        score=0.95,
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = (context,)

    rag_query_service = AsyncMock()
    rag_query_service.execute.return_value = RAGResponse(
        answer="KnowFlow processes documents.",
        citations=(),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
        evaluation_contexts=(context.content,),
    )

    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    answer_evaluator = AsyncMock()
    answer_evaluator.evaluate.return_value = SimpleNamespace(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.75,
    )

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    result = await executor.execute(
        organization_id=organization_id,
        case=case,
        mode=EvaluationRunMode.ANSWER_ONLY,
        config=config,
    )

    retrieval_evaluator.evaluate.assert_not_called()
    rag_query_service.execute.assert_awaited_once()
    answer_evaluator.evaluate.assert_awaited_once()

    answer_case = answer_evaluator.evaluate.await_args.args[0]
    assert answer_case.expected_citation_ids == frozenset({str(chunk_id)})
    assert answer_case.contexts == (context.content,)

    assert result.retrieval_metrics is None
    assert result.answer_metrics is not None


@pytest.mark.asyncio
async def test_execute_converts_dataset_chunk_ids_to_strings():
    organization_id = uuid4()
    relevant_chunk_id = uuid4()
    expected_citation_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
        relevant_chunks={relevant_chunk_id: 3},
        expected_citations=frozenset({expected_citation_id}),
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    context = RetrievedContext(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=relevant_chunk_id,
        chunk_index=0,
        content="KnowFlow processes documents.",
        page_numbers=(1,),
        start_char=0,
        end_char=30,
        score=0.95,
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = (context,)

    rag_query_service = AsyncMock()
    rag_query_service.execute.return_value = RAGResponse(
        answer="KnowFlow processes documents.",
        citations=(),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
        evaluation_contexts=(context.content,),
    )

    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    retrieval_evaluator.evaluate.return_value = SimpleNamespace(
        recall=1.0,
        precision=0.2,
        mrr=1.0,
        ndcg=1.0,
    )

    answer_evaluator = AsyncMock()
    answer_evaluator.evaluate.return_value = SimpleNamespace(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.75,
    )

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    await executor.execute(
        organization_id=organization_id,
        case=case,
        mode=EvaluationRunMode.FULL,
        config=config,
    )

    retrieval_case = retrieval_evaluator.evaluate.call_args.kwargs["evaluation_case"]
    assert retrieval_case.relevance_by_chunk_id == {
        str(relevant_chunk_id): 3,
    }

    answer_case = answer_evaluator.evaluate.await_args.args[0]
    assert answer_case.expected_citation_ids == frozenset({str(expected_citation_id)})


@pytest.mark.asyncio
async def test_execute_raises_when_retrieval_mode_has_no_relevant_chunks():
    organization_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = ()

    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    rag_config_mapper = Mock(spec=RAGConfigMapper)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=AsyncMock(),
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=AsyncMock(),
        rag_config_mapper=rag_config_mapper,
    )

    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    with pytest.raises(
        ValueError,
        match="relevance_by_chunk_id cannot be empty",
    ):
        await executor.execute(
            organization_id=organization_id,
            case=case,
            mode=EvaluationRunMode.RETRIEVAL_ONLY,
            config=config,
        )

    retrieval_evaluator.evaluate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing_component", "mode"),
    [
        ("retrieval", EvaluationRunMode.FULL),
        ("rag", EvaluationRunMode.ANSWER_ONLY),
        ("answer", EvaluationRunMode.ANSWER_ONLY),
    ],
)
async def test_execute_propagates_dependency_errors(failing_component, mode):
    organization_id = uuid4()
    chunk_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
        relevant_chunks={chunk_id: 3},
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = (
        RetrievedContext(
            evidence_id="evidence-1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_id=chunk_id,
            chunk_index=0,
            content="KnowFlow processes documents.",
            page_numbers=(1,),
            start_char=0,
            end_char=30,
            score=0.95,
        ),
    )

    rag_query_service = AsyncMock()
    rag_query_service.execute.return_value = RAGResponse(
        answer="KnowFlow processes documents.",
        citations=(),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
        evaluation_contexts=("KnowFlow processes documents.",),
    )

    retrieval_evaluator = Mock(spec=RetrievalEvaluator)
    retrieval_evaluator.evaluate.return_value = SimpleNamespace(
        recall=1.0,
        precision=0.2,
        mrr=1.0,
        ndcg=1.0,
    )

    answer_evaluator = AsyncMock()
    answer_evaluator.evaluate.return_value = SimpleNamespace(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.75,
    )

    expected_error = RuntimeError(f"{failing_component} failed")

    if failing_component == "retrieval":
        retrieval_service.retrieve.side_effect = expected_error
    elif failing_component == "rag":
        rag_query_service.execute.side_effect = expected_error
    else:
        answer_evaluator.evaluate.side_effect = expected_error

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=retrieval_evaluator,
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    with pytest.raises(RuntimeError, match=f"{failing_component} failed"):
        await executor.execute(
            organization_id=organization_id,
            case=case,
            mode=mode,
            config=config,
        )


@pytest.mark.asyncio
async def test_execute_uses_semantic_citation_evaluation_without_expected_citations():
    organization_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does KnowFlow work?",
    )

    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )

    retrieval_service = AsyncMock()
    retrieval_service.retrieve.return_value = ()

    rag_query_service = AsyncMock()
    rag_query_service.execute.return_value = RAGResponse(
        answer="I don't have enough evidence to answer.",
        citations=(),
        input_tokens=0,
        output_tokens=0,
        latency_ms=10,
        abstained=True,
    )

    answer_evaluator = AsyncMock()
    answer_evaluator.evaluate.return_value = SimpleNamespace(
        faithfulness=1.0,
        answer_relevancy=0.8,
        citation_accuracy=0.0,
    )

    rag_config_mapper = Mock(spec=RAGConfigMapper)
    rag_config_mapper.map.return_value = SimpleNamespace(retrieval_limit=5)

    executor = DefaultEvaluationPipelineExecutor(
        retrieval_service=retrieval_service,
        rag_query_service=rag_query_service,
        retrieval_evaluator=Mock(spec=RetrievalEvaluator),
        answer_evaluator=answer_evaluator,
        rag_config_mapper=rag_config_mapper,
    )

    result = await executor.execute(
        organization_id=organization_id,
        case=case,
        mode=EvaluationRunMode.ANSWER_ONLY,
        config=config,
    )

    answer_case = answer_evaluator.evaluate.await_args.args[0]

    assert answer_case.expected_citation_ids is None
    assert answer_case.contexts == ()
    assert result.answer_metrics is not None
