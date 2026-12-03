from openai import AsyncOpenAI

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
    ) -> tuple[Embedding, ...]:
        if not texts:
            return ()

        if any(not text.strip() for text in texts):
            raise ValueError("Embedding texts cannot be empty")

        response = await self._client.embeddings.create(
            model=self._model,
            input=list(texts),
            dimensions=self._dimensions,
        )

        ordered_data = sorted(response.data, key=lambda item: item.index)

        if len(ordered_data) != len(texts):
            raise ValueError("Embedding response count does not match input count")

        return tuple(
            Embedding(
                vector=tuple(item.embedding),
                model=self._model,
            )
            for item in ordered_data
        )
