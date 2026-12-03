from unittest.mock import patch

import pytest

from knowflow.config import Settings
from knowflow.infrastructure.embeddings.openai_embedding_provider import (
    OpenAIEmbeddingProvider,
)
from knowflow.infrastructure.embeddings.openai_embedding_provider_factory import (
    create_openai_embedding_provider,
)


def test_create_openai_embedding_provider():
    settings = Settings(
        openai_api_key="test-api-key",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_dimensions=1536,
    )

    with patch(
        "knowflow.infrastructure.embeddings.openai_embedding_provider_factory.AsyncOpenAI"
    ) as openai_client:
        provider = create_openai_embedding_provider(settings)

    assert isinstance(provider, OpenAIEmbeddingProvider)

    openai_client.assert_called_once_with(
        api_key="test-api-key",
    )


def test_create_openai_embedding_provider_uses_custom_settings():
    settings = Settings(
        openai_api_key="test-api-key",
        openai_embedding_model="custom-model",
        openai_embedding_dimensions=768,
    )

    with patch(
        "knowflow.infrastructure.embeddings.openai_embedding_provider_factory.AsyncOpenAI"
    ):
        provider = create_openai_embedding_provider(settings)

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert provider._model == "custom-model"
    assert provider._dimensions == 768


def test_create_openai_embedding_provider_requires_api_key():
    settings = Settings(openai_api_key=None)

    with pytest.raises(
        ValueError,
        match="OPENAI_API_KEY must be configured",
    ):
        create_openai_embedding_provider(settings)
