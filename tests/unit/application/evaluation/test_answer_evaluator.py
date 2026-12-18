from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from knowflow.application.dto.answer_evaluation_case import AnswerEvaluationCase
from knowflow.application.dto.answer_judge_result import AnswerJudgeResult
from knowflow.application.dto.citation import Citation
from knowflow.application.dto.rag_response import RAGResponse
from knowflow.application.evaluation.answer_evaluator import AnswerEvaluator
from knowflow.application.evaluation.citation_evaluator import CitationEvaluator

ORGANIZATION_ID = uuid4()

VALID_JUDGE_METADATA = {
    "provider": "openai",
    "model": "gpt-4.1-mini",
    "input_tokens": 120,
    "output_tokens": 45,
    "latency_ms": 250,
}


@pytest.fixture
def rag_response() -> RAGResponse:
    citation = Citation(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="Relevant evidence content.",
        page_numbers=(1,),
        start_char=0,
        end_char=27,
    )

    return RAGResponse(
        answer="This is an evaluated answer.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=50,
        latency_ms=200,
    )


@pytest.fixture
def answer_judge() -> Mock:
    judge = Mock()
    judge.evaluate = AsyncMock()
    return judge


@pytest.fixture
def citation_evaluator() -> Mock:
    evaluator = Mock(spec=CitationEvaluator)
    evaluator.evaluate.return_value = 0.75
    return evaluator


@pytest.fixture
def answer_evaluator(
    answer_judge: Mock,
    citation_evaluator: Mock,
    metrics_recorder: AsyncMock,
) -> AnswerEvaluator:
    return AnswerEvaluator(
        answer_judge=answer_judge,
        citation_evaluator=citation_evaluator,
        metrics_recorder=metrics_recorder,
    )


@pytest.fixture
def metrics_recorder() -> AsyncMock:
    return AsyncMock()


async def test_uses_deterministic_citation_accuracy_when_ground_truth_exists(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    citation_evaluator: Mock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.return_value = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.5,
        **VALID_JUDGE_METADATA,
    )

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
        expected_citation_ids=frozenset({"evidence-1"}),
    )

    result = await answer_evaluator.evaluate(case)

    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.8
    assert result.citation_accuracy == 0.75

    citation_evaluator.evaluate.assert_called_once_with(
        rag_response.citations,
        frozenset({"evidence-1"}),
    )


async def test_uses_judge_citation_accuracy_without_ground_truth(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    citation_evaluator: Mock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.return_value = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.7,
        **VALID_JUDGE_METADATA,
    )

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    result = await answer_evaluator.evaluate(case)

    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.8
    assert result.citation_accuracy == 0.7

    citation_evaluator.evaluate.assert_not_called()


async def test_raises_when_judge_does_not_evaluate_citations_without_ground_truth(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.return_value = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        **VALID_JUDGE_METADATA,
    )

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    with pytest.raises(
        ValueError,
        match="The answer judge must provide citation_accuracy",
    ):
        await answer_evaluator.evaluate(case)


async def test_always_invokes_answer_judge(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.return_value = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.7,
        **VALID_JUDGE_METADATA,
    )

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    await answer_evaluator.evaluate(case)

    answer_judge.evaluate.assert_awaited_once_with(case)


async def test_records_successful_evaluation_metric(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    metrics_recorder: AsyncMock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.return_value = AnswerJudgeResult(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.7,
        **VALID_JUDGE_METADATA,
    )

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    await answer_evaluator.evaluate(case)

    metrics_recorder.record.assert_awaited_once()
    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == ORGANIZATION_ID
    assert metric.operation == "answer_evaluation"
    assert metric.provider == "openai"
    assert metric.model == "gpt-4.1-mini"
    assert metric.input_tokens == 120
    assert metric.output_tokens == 45
    assert metric.latency_ms == 250
    assert metric.status == "success"
    assert metric.error_type is None


async def test_records_failed_evaluation_metric(
    answer_evaluator: AnswerEvaluator,
    answer_judge: Mock,
    metrics_recorder: AsyncMock,
    rag_response: RAGResponse,
) -> None:
    answer_judge.evaluate.side_effect = RuntimeError("Judge unavailable")

    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    with pytest.raises(RuntimeError, match="Judge unavailable"):
        await answer_evaluator.evaluate(case)

    metrics_recorder.record.assert_awaited_once()
    metric = metrics_recorder.record.await_args.args[0]

    assert metric.organization_id == ORGANIZATION_ID
    assert metric.operation == "answer_evaluation"
    assert metric.provider is None
    assert metric.model is None
    assert metric.input_tokens == 0
    assert metric.output_tokens == 0
    assert metric.status == "error"
    assert metric.error_type == "RuntimeError"
