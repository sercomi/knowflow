from fastapi import Request

from knowflow.application.ports.llm_provider import LLMProvider
from knowflow.infrastructure.llm.openai_llm_provider import OpenAILLMProvider


def get_llm_provider(request: Request) -> LLMProvider:
    client = request.app.state.openai_client

    if client is None:
        raise RuntimeError("OPENAI_API_KEY must be configured for LLM generation")

    return OpenAILLMProvider(client=client)
