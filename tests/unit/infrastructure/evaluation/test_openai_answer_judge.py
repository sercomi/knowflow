import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from knowflow.application.dto.answer_evaluation_case import AnswerEvaluationCase
from knowflow.application.dto.answer_judge_result import AnswerJudgeResult
from knowflow.application.dto.citation import Citation
from knowflow.application.dto.rag_response import RAGResponse
from knowflow.application.exceptions.llm_provider_error import LLMProviderError
from knowflow.application.exceptions.llm_provider_unavailable_error import (
    LLMProviderUnavailableError,
)
from knowflow.infrastructure.evaluation.openai_answer_judge import (
    OpenAIAnswerJudge,
)


@pytest.fixture
def evaluation_case() -> AnswerEvaluationCase:
    citation = Citation(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="Python is a programming language.",
        page_numbers=(1,),
        start_char=0,
        end_char=34,
    )

    response = RAGResponse(
        answer="Python is a programming language.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
    )

    return AnswerEvaluationCase(
        organization_id=uuid4(),
        query="What is Python?",
        rag_response=response,
        contexts=("Python is a programming language.",),
    )


@pytest.fixture
def openai_client() -> MagicMock:
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    return client


def openai_response(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    refusal=None,
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=45,
        ),
    )


@pytest.mark.asyncio
async def test_evaluate_returns_judge_result(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps(
            {
                "faithfulness": 1.0,
                "answer_relevancy": 0.9,
                "citation_accuracy": 0.8,
            }
        )
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    result = await judge.evaluate(evaluation_case)

    assert result == AnswerJudgeResult(
        faithfulness=1.0,
        answer_relevancy=0.9,
        citation_accuracy=0.8,
        provider="openai",
        model="gpt-4.1-mini",
        input_tokens=120,
        output_tokens=45,
        latency_ms=result.latency_ms,
    )
    assert result.latency_ms >= 0
    assert result.provider == "openai"
    assert result.model == "gpt-4.1-mini"
    assert result.input_tokens == 120
    assert result.output_tokens == 45


@pytest.mark.asyncio
async def test_evaluate_sends_expected_payload(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps(
            {
                "faithfulness": 1.0,
                "answer_relevancy": 1.0,
                "citation_accuracy": 0.8,
            }
        )
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    await judge.evaluate(evaluation_case)

    call_kwargs = openai_client.chat.completions.create.call_args.kwargs
    payload = json.loads(call_kwargs["messages"][1]["content"])

    assert call_kwargs["model"] == "gpt-4.1-mini"
    assert payload["query"] == evaluation_case.query
    assert payload["answer"] == evaluation_case.rag_response.answer
    assert payload["contexts"] == list(evaluation_case.contexts)
    assert payload["citations"] == [
        {
            "evidence_id": "evidence-1",
            "content": "Python is a programming language.",
        }
    ]


@pytest.mark.asyncio
async def test_evaluate_uses_null_citation_accuracy_with_ground_truth(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    case = AnswerEvaluationCase(
        organization_id=uuid4(),
        query=evaluation_case.query,
        rag_response=evaluation_case.rag_response,
        contexts=evaluation_case.contexts,
        expected_citation_ids=frozenset({"evidence-1"}),
    )

    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps(
            {
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "citation_accuracy": None,
            }
        )
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    result = await judge.evaluate(case)

    call_kwargs = openai_client.chat.completions.create.call_args.kwargs
    schema = call_kwargs["response_format"]["json_schema"]["schema"]

    assert schema["properties"]["citation_accuracy"] == {"type": "null"}
    assert result.citation_accuracy is None
    assert result.provider == "openai"
    assert result.model == "gpt-4.1-mini"
    assert result.input_tokens == 120
    assert result.output_tokens == 45
    assert result.latency_ms >= 0


@pytest.mark.asyncio
async def test_evaluate_rejects_empty_choices(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = SimpleNamespace(choices=[])

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="no choices"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_refusal(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    refusal="I cannot evaluate this request.",
                )
            )
        ]
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="refused"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_invalid_json(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        "not-valid-json"
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="invalid JSON"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_invalid_scores(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps(
            {
                "faithfulness": 1.5,
                "answer_relevancy": 0.8,
                "citation_accuracy": 0.9,
            }
        )
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="invalid evaluation structure"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_empty_content(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(None)

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="empty response"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_non_object_json(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps(["invalid"])
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="invalid response structure"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_rejects_missing_fields(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.return_value = openai_response(
        json.dumps({"faithfulness": 0.9})
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="invalid evaluation structure"):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError(request=MagicMock()),
        APITimeoutError(request=MagicMock()),
        RateLimitError(
            "Rate limit exceeded",
            response=MagicMock(),
            body=None,
        ),
    ],
)
async def test_evaluate_maps_availability_errors(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
    error: Exception,
) -> None:
    openai_client.chat.completions.create.side_effect = error

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderUnavailableError):
        await judge.evaluate(evaluation_case)


@pytest.mark.asyncio
async def test_evaluate_maps_api_status_errors(
    openai_client: MagicMock,
    evaluation_case: AnswerEvaluationCase,
) -> None:
    openai_client.chat.completions.create.side_effect = APIStatusError(
        "Internal server error",
        response=MagicMock(),
        body=None,
    )

    judge = OpenAIAnswerJudge(
        client=openai_client,
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderError, match="request failed"):
        await judge.evaluate(evaluation_case)
