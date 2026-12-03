from unittest.mock import AsyncMock, MagicMock

import pytest

from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.embeddings.openai_embedding_provider import (
    OpenAIEmbeddingProvider,
)


@pytest.fixture
def client():
    return MagicMock()


@pytest.fixture
def provider(client):
    return OpenAIEmbeddingProvider(
        client=client,
        model="text-embedding-3-small",
        dimensions=3,
    )


@pytest.mark.asyncio
async def test_embed_texts_returns_embeddings_in_input_order(
    client,
    provider,
):
    client.embeddings.create = AsyncMock(
        return_value=MagicMock(
            data=[
                MagicMock(index=1, embedding=[0.4, 0.5, 0.6]),
                MagicMock(index=0, embedding=[0.1, 0.2, 0.3]),
            ]
        )
    )

    result = await provider.embed_texts(texts=("First text", "Second text"))

    assert result == (
        Embedding(
            vector=(0.1, 0.2, 0.3),
            model="text-embedding-3-small",
        ),
        Embedding(
            vector=(0.4, 0.5, 0.6),
            model="text-embedding-3-small",
        ),
    )

    client.embeddings.create.assert_awaited_once_with(
        model="text-embedding-3-small",
        input=["First text", "Second text"],
        dimensions=3,
    )


@pytest.mark.asyncio
async def test_embed_texts_returns_empty_tuple_without_api_call(
    client,
    provider,
):
    result = await provider.embed_texts(texts=())

    assert result == ()
    client.embeddings.create.assert_not_called()


@pytest.mark.asyncio
async def test_embed_texts_rejects_blank_text(
    client,
    provider,
):
    with pytest.raises(ValueError, match="texts cannot be empty"):
        await provider.embed_texts(texts=("Valid text", "   "))

    client.embeddings.create.assert_not_called()


@pytest.mark.asyncio
async def test_embed_texts_rejects_response_count_mismatch(
    client,
    provider,
):
    client.embeddings.create = AsyncMock(
        return_value=MagicMock(
            data=[
                MagicMock(index=0, embedding=[0.1, 0.2, 0.3]),
            ]
        )
    )

    with pytest.raises(
        ValueError,
        match="response count does not match",
    ):
        await provider.embed_texts(texts=("First text", "Second text"))
