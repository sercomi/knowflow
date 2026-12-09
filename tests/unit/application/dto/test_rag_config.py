import pytest

from knowflow.application.dto.rag_config import RAGConfig


def test_create_rag_config() -> None:
    config = RAGConfig(
        model="gpt-4.1-mini",
        model_context_window=128000,
        max_context_tokens=6000,
        max_output_tokens=2000,
        temperature=0.0,
        retrieval_limit=10,
    )

    assert config.model == "gpt-4.1-mini"
    assert config.model_context_window == 128000
    assert config.max_context_tokens == 6000
    assert config.max_output_tokens == 2000
    assert config.temperature == 0.0
    assert config.retrieval_limit == 10


@pytest.mark.parametrize("model", ["", " "])
def test_reject_empty_model(model: str) -> None:
    with pytest.raises(ValueError, match="model must not be empty"):
        RAGConfig(
            model=model,
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0.0,
        )


@pytest.mark.parametrize("value", [0, -1])
def test_reject_invalid_model_context_window(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="model_context_window must be greater than or equal to 1",
    ):
        RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=value,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0.0,
        )


@pytest.mark.parametrize("value", [0, -1])
def test_reject_invalid_max_context_tokens(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="max_context_tokens must be greater than or equal to 1",
    ):
        RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=value,
            max_output_tokens=2000,
            temperature=0.0,
        )


@pytest.mark.parametrize("value", [0, -1])
def test_reject_invalid_max_output_tokens(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="max_output_tokens must be greater than or equal to 1",
    ):
        RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=value,
            temperature=0.0,
        )


@pytest.mark.parametrize("value", [-0.1, 2.1])
def test_reject_invalid_temperature(value: float) -> None:
    with pytest.raises(
        ValueError,
        match="temperature must be between 0.0 and 2.0",
    ):
        RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=value,
        )


@pytest.mark.parametrize("value", [0, -1])
def test_reject_invalid_retrieval_limit(value: int) -> None:
    with pytest.raises(
        ValueError,
        match="retrieval_limit must be greater than or equal to 1",
    ):
        RAGConfig(
            model="gpt-4.1-mini",
            model_context_window=128000,
            max_context_tokens=6000,
            max_output_tokens=2000,
            temperature=0.0,
            retrieval_limit=value,
        )


def test_rag_config_is_immutable() -> None:
    config = RAGConfig(
        model="gpt-4.1-mini",
        model_context_window=128000,
        max_context_tokens=6000,
        max_output_tokens=2000,
        temperature=0.0,
    )

    with pytest.raises(AttributeError):
        config.model = "another-model"  # type: ignore[misc]
