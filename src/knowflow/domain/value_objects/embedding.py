from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Embedding:
    vector: tuple[float, ...]
    model: str

    def __post_init__(self) -> None:
        if not self.vector:
            raise ValueError("Embedding vector cannot be empty")

        if not self.model.strip():
            raise ValueError("Embedding model cannot be empty")

        if not all(isfinite(value) for value in self.vector):
            raise ValueError("Embedding vector must contain finite values")

    @property
    def dimensions(self) -> int:
        return len(self.vector)
