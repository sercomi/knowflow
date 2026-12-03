from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 150

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero")

        if self.chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
