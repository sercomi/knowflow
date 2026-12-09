import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import APIConnectionError

from knowflow.application.dto.llm_request import LLMRequest
from knowflow.application.exceptions.llm_provider_error import (
    LLMProviderError,
)
from knowflow.application.exceptions.llm_provider_unavailable_error import (
    LLMProviderUnavailableError,
)
from knowflow.infrastructure.llm.openai_llm_provider import (
    OpenAILLMProvider,
)


@pytest.mark.asyncio
async def test_generate_returns_structured_llm_response() -> None:
    client = AsyncMock()

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "KnowFlow utiliza una arquitectura modular.",
                            "evidence_ids": ["ev_001", "ev_002"],
                            "abstained": False,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=SimpleNamespace(
            prompt_tokens=150,
            completion_tokens=80,
        ),
    )

    provider = OpenAILLMProvider(client=client)

    request = LLMRequest(
        system_prompt="Answer using the provided evidence.",
        user_prompt="Explain the architecture.",
        model="gpt-4.1-mini",
    )

    result = await provider.generate(request)

    assert result.content == "KnowFlow utiliza una arquitectura modular."
    assert result.evidence_ids == ("ev_001", "ev_002")
    assert result.abstained is False
    assert result.model == "gpt-4.1-mini"
    assert result.input_tokens == 150
    assert result.output_tokens == 80
    assert result.latency_ms >= 0

    client.chat.completions.create.assert_awaited_once()

    call_kwargs = client.chat.completions.create.call_args.kwargs

    assert call_kwargs["model"] == "gpt-4.1-mini"
    assert call_kwargs["temperature"] == 0.0
    assert call_kwargs["max_tokens"] == 2000

    assert call_kwargs["messages"] == [
        {
            "role": "system",
            "content": "Answer using the provided evidence.",
        },
        {
            "role": "user",
            "content": "Explain the architecture.",
        },
    ]

    assert call_kwargs["response_format"]["type"] == "json_schema"
    assert call_kwargs["response_format"]["json_schema"]["strict"] is True

    schema = call_kwargs["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["abstained"] == {"type": "boolean"}
    assert "abstained" in schema["required"]


@pytest.mark.asyncio
async def test_generate_returns_abstained_response() -> None:
    client = AsyncMock()

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "No dispongo de evidencias suficientes.",
                            "evidence_ids": [],
                            "abstained": True,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=SimpleNamespace(
            prompt_tokens=150,
            completion_tokens=20,
        ),
    )

    provider = OpenAILLMProvider(client=client)

    result = await provider.generate(
        LLMRequest(
            system_prompt="System prompt",
            user_prompt="User prompt",
            model="gpt-4.1-mini",
        )
    )

    assert result.abstained is True
    assert result.evidence_ids == ()
    assert result.content == "No dispongo de evidencias suficientes."


@pytest.mark.asyncio
async def test_generate_raises_error_when_model_refuses() -> None:
    client = AsyncMock()

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    refusal="Request refused",
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    request = LLMRequest(
        system_prompt="System prompt",
        user_prompt="User prompt",
        model="gpt-4.1-mini",
    )

    with pytest.raises(
        LLMProviderError,
        match="The LLM refused to generate a response",
    ):
        await provider.generate(request)


@pytest.mark.asyncio
async def test_generate_raises_error_when_response_content_is_none() -> None:
    client = AsyncMock()

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    request = LLMRequest(
        system_prompt="System prompt",
        user_prompt="User prompt",
        model="gpt-4.1-mini",
    )

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an empty response",
    ):
        await provider.generate(request)


@pytest.mark.asyncio
async def test_generate_propagates_openai_errors() -> None:
    client = AsyncMock()
    error = APIConnectionError(request=MagicMock())

    client.chat.completions.create.side_effect = error

    provider = OpenAILLMProvider(client=client)

    request = LLMRequest(
        system_prompt="System prompt",
        user_prompt="User prompt",
        model="gpt-4.1-mini",
    )

    with pytest.raises(LLMProviderUnavailableError):
        await provider.generate(request)


@pytest.mark.asyncio
async def test_generate_rejects_empty_choices() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(LLMProviderError, match="The LLM returned no choices"):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_invalid_json() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="invalid json",
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(LLMProviderError, match="The LLM returned invalid JSON"):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_missing_content() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"evidence_ids": ["ev_001"], "abstained": false}',
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_missing_abstained() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "Answer",
                            "evidence_ids": ["ev_001"],
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.parametrize("abstained", [None, 0, 1, "true", "false"])
@pytest.mark.asyncio
async def test_generate_rejects_non_boolean_abstained(
    abstained: object,
) -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "Answer",
                            "evidence_ids": ["ev_001"],
                            "abstained": abstained,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_non_list_evidence_ids() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "Answer",
                            "evidence_ids": "ev_001",
                            "abstained": False,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_non_string_evidence_ids() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "Answer",
                            "evidence_ids": [123],
                            "abstained": False,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )


@pytest.mark.asyncio
async def test_generate_rejects_duplicate_evidence_ids() -> None:
    client = AsyncMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "content": "Answer",
                            "evidence_ids": ["ev_001", "ev_001"],
                            "abstained": False,
                        }
                    ),
                    refusal=None,
                )
            )
        ],
        model="gpt-4.1-mini",
        usage=None,
    )

    provider = OpenAILLMProvider(client=client)

    with pytest.raises(
        LLMProviderError,
        match="The LLM returned an invalid response structure",
    ):
        await provider.generate(
            LLMRequest(
                system_prompt="System prompt",
                user_prompt="User prompt",
                model="gpt-4.1-mini",
            )
        )
