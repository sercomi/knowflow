import json
from time import perf_counter

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from knowflow.application.dto.llm_request import LLMRequest
from knowflow.application.dto.llm_response import LLMResponse
from knowflow.application.exceptions.llm_provider_error import (
    LLMProviderError,
)
from knowflow.application.exceptions.llm_provider_unavailable_error import (
    LLMProviderUnavailableError,
)
from knowflow.application.ports.llm_provider import LLMProvider


class OpenAILLMProvider(LLMProvider):
    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start_time = perf_counter()

        try:
            response = await self._client.chat.completions.create(
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                messages=[
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": request.user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rag_response",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string"},
                                "evidence_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "abstained": {"type": "boolean"},
                            },
                            "required": ["content", "evidence_ids", "abstained"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
        except (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
        ) as exc:
            raise LLMProviderUnavailableError(
                "The LLM provider is temporarily unavailable"
            ) from exc
        except APIStatusError as exc:
            raise LLMProviderError("The LLM provider request failed") from exc

        latency_ms = int((perf_counter() - start_time) * 1000)

        if not response.choices:
            raise LLMProviderError("The LLM returned no choices")

        message = response.choices[0].message

        if message.refusal:
            raise LLMProviderError("The LLM refused to generate a response")

        if message.content is None:
            raise LLMProviderError("The LLM returned an empty response")

        try:
            result = json.loads(message.content)
        except json.JSONDecodeError as exc:
            raise LLMProviderError("The LLM returned invalid JSON") from exc

        if (
            not isinstance(result, dict)
            or not isinstance(result.get("content"), str)
            or not result["content"].strip()
            or not isinstance(result.get("evidence_ids"), list)
            or not isinstance(result.get("abstained"), bool)
            or not all(
                isinstance(evidence_id, str) and evidence_id.strip()
                for evidence_id in result["evidence_ids"]
            )
            or len(result["evidence_ids"]) != len(set(result["evidence_ids"]))
        ):
            raise LLMProviderError("The LLM returned an invalid response structure")

        usage = response.usage

        return LLMResponse(
            provider="openai",
            content=result["content"],
            evidence_ids=tuple(result["evidence_ids"]),
            abstained=result["abstained"],
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )
