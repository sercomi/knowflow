import pytest

from knowflow.application.dto.embedding_generation_result import (
    EmbeddingGenerationResult,
)


@pytest.mark.unit
def test_create_embedding_generation_result() -> None:
    result = EmbeddingGenerationResult(
        embeddings=(),
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=0,
    )

    assert result.embeddings == ()
    assert result.provider == "openai"
    assert result.model == "text-embedding-3-small"
    assert result.input_tokens == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", ""),
        ("provider", " "),
        ("model", ""),
        ("model", " "),
        ("input_tokens", -1),
    ],
)
def test_create_embedding_generation_result_rejects_invalid_values(
    field: str,
    value: str | int,
) -> None:
    values = {
        "embeddings": (),
        "provider": "openai",
        "model": "text-embedding-3-small",
        "input_tokens": 100,
    }
    values[field] = value

    with pytest.raises(ValueError):
        EmbeddingGenerationResult(**values)


@pytest.mark.unit
def test_create_embedding_generation_result_without_provider() -> None:
    result = EmbeddingGenerationResult(
        embeddings=(),
        provider=None,
        model=None,
        input_tokens=0,
    )

    assert result.provider is None
    assert result.model is None
    assert result.input_tokens == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", None),
        (None, "text-embedding-3-small"),
    ],
)
def test_create_embedding_generation_result_rejects_partial_provider_metadata(
    provider: str | None,
    model: str | None,
) -> None:
    with pytest.raises(ValueError, match="both be None or non-None"):
        EmbeddingGenerationResult(
            embeddings=(),
            provider=provider,
            model=model,
            input_tokens=0,
        )
