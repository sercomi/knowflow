from typing import Protocol

from knowflow.domain.value_objects.embedding import Embedding


class EmbeddingProvider(Protocol):
    async def embed_texts(
        self,
        *,
        texts: tuple[str, ...],
    ) -> tuple[Embedding, ...]: ...
