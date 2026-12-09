from typing import cast
from unittest.mock import MagicMock

from openai import AsyncOpenAI

from knowflow.config import Settings
from knowflow.infrastructure.embeddings.openai_embedding_provider import (
    OpenAIEmbeddingProvider,
)
from knowflow.infrastructure.embeddings.openai_embedding_provider_factory import (
    create_openai_embedding_provider,
)


def create_mock_client() -> AsyncOpenAI:
    return cast(AsyncOpenAI, MagicMock(spec=AsyncOpenAI))


def test_create_openai_embedding_provider():
    settings = Settings(
        openai_api_key="test-api-key",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_dimensions=1536,
    )
    client = create_mock_client()

    provider = create_openai_embedding_provider(
        settings,
        client=client,
    )

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider._client is client


def test_create_openai_embedding_provider_uses_custom_settings():
    settings = Settings(
        openai_api_key="test-api-key",
        openai_embedding_model="custom-model",
        openai_embedding_dimensions=768,
    )
    client = create_mock_client()

    provider = create_openai_embedding_provider(
        settings,
        client=client,
    )

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider._client is client
    assert provider._model == "custom-model"
    assert provider._dimensions == 768


def test_create_openai_embedding_provider_does_not_require_api_key():
    settings = Settings(openai_api_key=None)
    client = create_mock_client()

    provider = create_openai_embedding_provider(
        settings,
        client=client,
    )

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider._client is client
