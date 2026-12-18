from typing import Protocol

from knowflow.application.dto.embedding_provider_result import (
    EmbeddingProviderResult,
)


class EmbeddingProvider(Protocol):
    async def embed_texts(
        self,
        *,
        texts: tuple[str, ...],
    ) -> EmbeddingProviderResult: ...
