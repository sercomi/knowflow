import pytest

from knowflow.application.dto.rag_config import RAGConfig
from knowflow.application.evaluation.rag_config_mapper import RAGConfigMapper
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)


@pytest.fixture
def mapper() -> RAGConfigMapper:
    return RAGConfigMapper()


@pytest.fixture
def config() -> EvaluationRunConfig:
    return EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 5},
            "generation": {
                "model": "gpt-4.1-mini",
                "model_context_window": 128000,
                "max_context_tokens": 8000,
                "max_output_tokens": 2000,
                "temperature": 0.0,
            },
        },
    )


def test_map_returns_rag_config(
    mapper: RAGConfigMapper,
    config: EvaluationRunConfig,
) -> None:
    result = mapper.map(config)

    assert result == RAGConfig(
        model="gpt-4.1-mini",
        model_context_window=128000,
        max_context_tokens=8000,
        max_output_tokens=2000,
        temperature=0.0,
        retrieval_limit=5,
    )


def test_map_rejects_missing_root_key(
    mapper: RAGConfigMapper,
) -> None:
    config = EvaluationRunConfig(
        snapshot={"retrieval": {"top_k": 5}},
    )

    with pytest.raises(ValueError, match="Missing configuration keys"):
        mapper.map(config)


def test_map_rejects_unexpected_root_key(
    mapper: RAGConfigMapper,
    config: EvaluationRunConfig,
) -> None:
    invalid_config = EvaluationRunConfig(
        snapshot={
            "retrieval": dict(config.snapshot["retrieval"]),
            "generation": dict(config.snapshot["generation"]),
            "extra": {},
        },
    )

    with pytest.raises(ValueError, match="Unexpected configuration keys"):
        mapper.map(invalid_config)


@pytest.mark.parametrize(
    ("retrieval", "generation"),
    [
        ([], {"model": "test"}),
        ({"top_k": 5}, []),
    ],
)
def test_map_rejects_invalid_nested_configuration(
    mapper: RAGConfigMapper,
    retrieval: object,
    generation: object,
) -> None:
    config = EvaluationRunConfig(
        snapshot={
            "retrieval": retrieval,
            "generation": generation,
        },
    )

    with pytest.raises(ValueError, match="configuration must be a mapping"):
        mapper.map(config)


def test_map_rejects_missing_retrieval_key(
    mapper: RAGConfigMapper,
    config: EvaluationRunConfig,
) -> None:
    invalid_config = EvaluationRunConfig(
        snapshot={
            "retrieval": {},
            "generation": dict(config.snapshot["generation"]),
        },
    )

    with pytest.raises(ValueError, match="Missing configuration keys"):
        mapper.map(invalid_config)


def test_map_rejects_unexpected_generation_key(
    mapper: RAGConfigMapper,
    config: EvaluationRunConfig,
) -> None:
    generation = dict(config.snapshot["generation"])
    generation["extra"] = True

    invalid_config = EvaluationRunConfig(
        snapshot={
            "retrieval": dict(config.snapshot["retrieval"]),
            "generation": generation,
        },
    )

    with pytest.raises(ValueError, match="Unexpected configuration keys"):
        mapper.map(invalid_config)


@pytest.mark.parametrize(
    ("retrieval", "generation", "message"),
    [
        (
            {"top_k": True},
            {
                "model": "test",
                "model_context_window": 1000,
                "max_context_tokens": 500,
                "max_output_tokens": 200,
                "temperature": 0.0,
            },
            "retrieval.top_k must be an integer",
        ),
        (
            {"top_k": 5},
            {
                "model": "test",
                "model_context_window": True,
                "max_context_tokens": 500,
                "max_output_tokens": 200,
                "temperature": 0.0,
            },
            "generation.model_context_window must be an integer",
        ),
        (
            {"top_k": 5},
            {
                "model": "test",
                "model_context_window": 1000,
                "max_context_tokens": 500,
                "max_output_tokens": 200,
                "temperature": True,
            },
            "generation.temperature must be a number",
        ),
    ],
)
def test_map_rejects_invalid_types(
    mapper: RAGConfigMapper,
    retrieval: dict[str, object],
    generation: dict[str, object],
    message: str,
) -> None:
    config = EvaluationRunConfig(
        snapshot={
            "retrieval": retrieval,
            "generation": generation,
        },
    )

    with pytest.raises(ValueError, match=message):
        mapper.map(config)


def test_map_rejects_invalid_rag_config_values(
    mapper: RAGConfigMapper,
) -> None:
    config = EvaluationRunConfig(
        snapshot={
            "retrieval": {"top_k": 0},
            "generation": {
                "model": "test",
                "model_context_window": 1000,
                "max_context_tokens": 500,
                "max_output_tokens": 200,
                "temperature": 0.0,
            },
        },
    )

    with pytest.raises(ValueError, match="retrieval_limit"):
        mapper.map(config)
