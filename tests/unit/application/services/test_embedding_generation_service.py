from unittest.mock import AsyncMock

import pytest

from knowflow.application.dto.embedding_provider_result import (
    EmbeddingProviderResult,
)
from knowflow.application.services.embedding_generation_service import (
    EmbeddingGenerationService,
)
from knowflow.domain.value_objects.embedding import Embedding


@pytest.fixture
def provider():
    return AsyncMock()


@pytest.fixture
def embeddings():
    return tuple(
        Embedding(
            vector=(float(index), 0.2, 0.3),
            model="text-embedding-3-small",
        )
        for index in range(5)
    )


def build_provider_result(
    embeddings: tuple[Embedding, ...],
    input_tokens: int = 10,
) -> EmbeddingProviderResult:
    return EmbeddingProviderResult(
        embeddings=embeddings,
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=input_tokens,
    )


@pytest.mark.asyncio
async def test_generate_returns_empty_result_without_provider_call(provider):
    service = EmbeddingGenerationService(provider=provider)

    result = await service.generate(texts=())

    assert result.embeddings == ()
    assert result.provider is None
    assert result.model is None
    assert result.input_tokens == 0
    provider.embed_texts.assert_not_called()


@pytest.mark.asyncio
async def test_generate_processes_texts_in_single_batch(provider, embeddings):
    provider.embed_texts.return_value = build_provider_result(
        embeddings[:2],
        input_tokens=10,
    )

    service = EmbeddingGenerationService(
        provider=provider,
        batch_size=100,
    )

    result = await service.generate(texts=("First", "Second"))

    assert result.embeddings == embeddings[:2]
    assert result.provider == "openai"
    assert result.model == "text-embedding-3-small"
    assert result.input_tokens == 10

    provider.embed_texts.assert_awaited_once_with(
        texts=("First", "Second"),
    )


@pytest.mark.asyncio
async def test_generate_splits_texts_into_batches(provider, embeddings):
    provider.embed_texts.side_effect = [
        build_provider_result(embeddings[:2], input_tokens=10),
        build_provider_result(embeddings[2:4], input_tokens=20),
        build_provider_result(embeddings[4:], input_tokens=5),
    ]

    service = EmbeddingGenerationService(
        provider=provider,
        batch_size=2,
    )

    texts = ("A", "B", "C", "D", "E")
    result = await service.generate(texts=texts)

    assert result.embeddings == embeddings
    assert result.provider == "openai"
    assert result.model == "text-embedding-3-small"
    assert result.input_tokens == 35
    assert provider.embed_texts.await_count == 3

    assert provider.embed_texts.await_args_list[0].kwargs["texts"] == (
        "A",
        "B",
    )
    assert provider.embed_texts.await_args_list[1].kwargs["texts"] == (
        "C",
        "D",
    )
    assert provider.embed_texts.await_args_list[2].kwargs["texts"] == ("E",)


@pytest.mark.asyncio
async def test_generate_rejects_batch_response_count_mismatch(provider):
    provider.embed_texts.return_value = build_provider_result(
        (
            Embedding(
                vector=(0.1, 0.2, 0.3),
                model="text-embedding-3-small",
            ),
        ),
    )

    service = EmbeddingGenerationService(
        provider=provider,
        batch_size=2,
    )

    with pytest.raises(
        ValueError,
        match="Embedding count does not match batch size",
    ):
        await service.generate(texts=("First", "Second"))


@pytest.mark.asyncio
async def test_generate_rejects_provider_metadata_changes(
    provider,
    embeddings,
):
    provider.embed_texts.side_effect = [
        build_provider_result(embeddings[:2]),
        EmbeddingProviderResult(
            embeddings=embeddings[2:4],
            provider="other-provider",
            model="other-model",
            input_tokens=10,
        ),
    ]

    service = EmbeddingGenerationService(
        provider=provider,
        batch_size=2,
    )

    with pytest.raises(
        ValueError,
        match="Embedding provider metadata changed between batches",
    ):
        await service.generate(texts=("A", "B", "C", "D"))


def test_generate_rejects_non_positive_batch_size(provider):
    with pytest.raises(ValueError, match="batch_size must be greater than 0"):
        EmbeddingGenerationService(
            provider=provider,
            batch_size=0,
        )
