from openai import AsyncOpenAI

from knowflow.application.ports.embedding_provider import EmbeddingProvider
from knowflow.config import Settings
from knowflow.infrastructure.embeddings.openai_embedding_provider import (
    OpenAIEmbeddingProvider,
)


def create_openai_embedding_provider(
    settings: Settings,
    *,
    client: AsyncOpenAI,
) -> EmbeddingProvider:
    return OpenAIEmbeddingProvider(
        client=client,
        model=settings.openai_embedding_model,
        dimensions=settings.openai_embedding_dimensions,
    )
