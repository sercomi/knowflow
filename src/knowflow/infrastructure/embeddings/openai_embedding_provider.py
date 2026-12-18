from openai import AsyncOpenAI

from knowflow.application.dto.embedding_provider_result import (
    EmbeddingProviderResult,
)
from knowflow.domain.value_objects.embedding import Embedding


class OpenAIEmbeddingProvider:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
    ) -> None:
        if not model.strip():
            raise ValueError("Embedding model cannot be empty")

        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive")

        self._client = client
        self._model = model
        self._dimensions = dimensions

    async def embed_texts(
        self,
        *,
        texts: tuple[str, ...],
    ) -> EmbeddingProviderResult:
        if not texts:
            return EmbeddingProviderResult(
                embeddings=(),
                provider="openai",
                model=self._model,
                input_tokens=0,
            )

        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not contain empty values")

        response = await self._client.embeddings.create(
            model=self._model,
            input=list(texts),
            dimensions=self._dimensions,
        )

        ordered_data = sorted(response.data, key=lambda item: item.index)

        if len(ordered_data) != len(texts):
            raise ValueError("Embedding count does not match input count")

        return EmbeddingProviderResult(
            embeddings=tuple(
                Embedding(vector=tuple(item.embedding), model=self._model)
                for item in ordered_data
            ),
            provider="openai",
            model=self._model,
            input_tokens=response.usage.prompt_tokens,
        )
