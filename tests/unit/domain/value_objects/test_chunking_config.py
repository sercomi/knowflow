from dataclasses import FrozenInstanceError

import pytest

from knowflow.domain.value_objects.chunking_config import ChunkingConfig


def test_chunking_config_uses_default_values() -> None:
    config = ChunkingConfig()

    assert config.chunk_size == 1000
    assert config.chunk_overlap == 150


def test_chunking_config_accepts_custom_values() -> None:
    config = ChunkingConfig(chunk_size=500, chunk_overlap=50)

    assert config.chunk_size == 500
    assert config.chunk_overlap == 50


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_chunking_config_rejects_invalid_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="Chunk size"):
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=0)


@pytest.mark.parametrize("chunk_overlap", [-1, -10])
def test_chunking_config_rejects_negative_overlap(chunk_overlap: int) -> None:
    with pytest.raises(ValueError, match="Chunk overlap cannot"):
        ChunkingConfig(chunk_size=1000, chunk_overlap=chunk_overlap)


def test_chunking_config_rejects_overlap_equal_to_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller than chunk size"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)


def test_chunking_config_rejects_overlap_greater_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller than chunk size"):
        ChunkingConfig(chunk_size=100, chunk_overlap=150)


def test_chunking_config_is_immutable() -> None:
    config = ChunkingConfig()

    with pytest.raises(FrozenInstanceError):
        config.chunk_size = 500  # type: ignore[misc]
