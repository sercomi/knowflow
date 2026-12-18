from dataclasses import dataclass

from knowflow.domain.value_objects.embedding import Embedding


@dataclass(frozen=True, slots=True)
class EmbeddingProviderResult:
    embeddings: tuple[Embedding, ...]
    provider: str
    model: str
    input_tokens: int

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider must not be empty")

        if not self.model.strip():
            raise ValueError("model must not be empty")

        if self.input_tokens < 0:
            raise ValueError("input_tokens must be greater than or equal to 0")
