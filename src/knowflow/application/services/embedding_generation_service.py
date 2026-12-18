from knowflow.application.dto.embedding_generation_result import (
    EmbeddingGenerationResult,
)
from knowflow.application.ports.embedding_provider import EmbeddingProvider
from knowflow.domain.value_objects.embedding import Embedding


class EmbeddingGenerationService:
    def __init__(
        self,
        *,
        provider: EmbeddingProvider,
        batch_size: int = 100,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        self._provider = provider
        self._batch_size = batch_size

    async def generate(
        self,
        *,
        texts: tuple[str, ...],
    ) -> EmbeddingGenerationResult:
        if not texts:
            return EmbeddingGenerationResult(
                embeddings=(),
                provider=None,
                model=None,
                input_tokens=0,
            )

        embeddings: list[Embedding] = []
        provider_name: str | None = None
        model_name: str | None = None
        total_input_tokens = 0

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            result = await self._provider.embed_texts(texts=batch)

            if len(result.embeddings) != len(batch):
                raise ValueError("Embedding count does not match batch size")

            if provider_name is None:
                provider_name = result.provider
                model_name = result.model
            elif provider_name != result.provider or model_name != result.model:
                raise ValueError("Embedding provider metadata changed between batches")

            embeddings.extend(result.embeddings)
            total_input_tokens += result.input_tokens

        return EmbeddingGenerationResult(
            embeddings=tuple(embeddings),
            provider=provider_name,
            model=model_name,
            input_tokens=total_input_tokens,
        )
