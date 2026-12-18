import pytest

from knowflow.application.dto.embedding_provider_result import (
    EmbeddingProviderResult,
)


@pytest.mark.unit
def test_create_embedding_provider_result() -> None:
    result = EmbeddingProviderResult(
        embeddings=(),
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=100,
    )

    assert result.embeddings == ()
    assert result.provider == "openai"
    assert result.model == "text-embedding-3-small"
    assert result.input_tokens == 100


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
def test_create_embedding_provider_result_rejects_invalid_values(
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
        EmbeddingProviderResult(**values)
