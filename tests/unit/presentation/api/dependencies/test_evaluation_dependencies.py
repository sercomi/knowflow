from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException, status
from openai import AsyncOpenAI

from knowflow.application.evaluation.answer_evaluator import AnswerEvaluator
from knowflow.application.evaluation.citation_evaluator import CitationEvaluator
from knowflow.infrastructure.evaluation.openai_answer_judge import (
    OpenAIAnswerJudge,
)
from knowflow.presentation.api.dependencies.evaluation import (
    get_answer_evaluator,
    get_answer_judge,
)


@pytest.mark.asyncio
async def test_get_answer_judge_returns_configured_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AsyncOpenAI(api_key="test-api-key")

    try:
        request = MagicMock()
        request.app.state.openai_client = client

        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_model",
            "gpt-4.1-mini",
        )
        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_temperature",
            0.0,
        )
        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_timeout",
            45.0,
        )

        judge = get_answer_judge(request)

        assert isinstance(judge, OpenAIAnswerJudge)
        assert judge._client is client
        assert judge._model == "gpt-4.1-mini"
        assert judge._temperature == 0.0
        assert judge._timeout == 45.0
    finally:
        await client.close()


def test_get_answer_judge_raises_when_client_is_missing() -> None:
    request = MagicMock()
    request.app.state.openai_client = None

    with pytest.raises(HTTPException) as exc_info:
        get_answer_judge(request)

    assert exc_info.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.detail == "Evaluation service is not configured"


@pytest.mark.asyncio
async def test_get_answer_evaluator_returns_configured_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AsyncOpenAI(api_key="test-api-key")

    try:
        request = MagicMock()
        request.app.state.openai_client = client

        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_model",
            "gpt-4.1-mini",
        )
        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_temperature",
            0.0,
        )
        monkeypatch.setattr(
            "knowflow.presentation.api.dependencies.evaluation.settings.openai_evaluation_timeout",
            45.0,
        )

        evaluator = get_answer_evaluator(request)

        assert isinstance(evaluator, AnswerEvaluator)
        assert isinstance(evaluator._citation_evaluator, CitationEvaluator)
        assert isinstance(evaluator._answer_judge, OpenAIAnswerJudge)
    finally:
        await client.close()
