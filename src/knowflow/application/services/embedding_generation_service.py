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
            raise ValueError("Batch size must be positive")

        self._provider = provider
        self._batch_size = batch_size

    async def generate(
        self,
        *,
        texts: tuple[str, ...],
    ) -> tuple[Embedding, ...]:
        if not texts:
            return ()

        embeddings: list[Embedding] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]

            batch_embeddings = await self._provider.embed_texts(
                texts=batch,
            )

            if len(batch_embeddings) != len(batch):
                raise ValueError("Embedding count does not match batch size")

            embeddings.extend(batch_embeddings)

        return tuple(embeddings)
