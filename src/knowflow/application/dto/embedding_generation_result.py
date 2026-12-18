from dataclasses import dataclass

from knowflow.domain.value_objects.embedding import Embedding


@dataclass(frozen=True, slots=True)
class EmbeddingGenerationResult:
    embeddings: tuple[Embedding, ...]
    provider: str | None
    model: str | None
    input_tokens: int

    def __post_init__(self) -> None:
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider and model must both be None or non-None")

        if self.provider is not None and not self.provider.strip():
            raise ValueError("provider must not be empty")

        if self.model is not None and not self.model.strip():
            raise ValueError("model must not be empty")

        if self.input_tokens < 0:
            raise ValueError("input_tokens must be greater than or equal to 0")

        if not self.embeddings and self.input_tokens > 0:
            raise ValueError("Empty embeddings cannot have input tokens")
