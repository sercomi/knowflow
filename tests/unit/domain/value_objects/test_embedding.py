from dataclasses import FrozenInstanceError

import pytest

from knowflow.domain.value_objects.embedding import Embedding


def test_embedding_is_created() -> None:
    embedding = Embedding(
        vector=(0.1, 0.2, 0.3),
        model="text-embedding-3-small",
    )

    assert embedding.vector == (0.1, 0.2, 0.3)
    assert embedding.model == "text-embedding-3-small"
    assert embedding.dimensions == 3


def test_embedding_rejects_empty_vector() -> None:
    with pytest.raises(ValueError, match="vector cannot be empty"):
        Embedding(vector=(), model="text-embedding-3-small")


@pytest.mark.parametrize("model", ["", " ", "\t"])
def test_embedding_rejects_empty_model(model: str) -> None:
    with pytest.raises(ValueError, match="model cannot be empty"):
        Embedding(vector=(0.1, 0.2), model=model)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_embedding_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError, match="finite values"):
        Embedding(
            vector=(0.1, value, 0.3),
            model="text-embedding-3-small",
        )


def test_embedding_is_immutable() -> None:
    embedding = Embedding(
        vector=(0.1, 0.2),
        model="text-embedding-3-small",
    )

    with pytest.raises(FrozenInstanceError):
        embedding.model = "another-model"  # type: ignore[misc]
