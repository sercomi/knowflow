from dataclasses import dataclass

from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding


@dataclass(frozen=True, slots=True)
class EmbeddedDocumentChunk:
    chunk: DocumentChunk
    embedding: Embedding

    def __post_init__(self) -> None:
        if not isinstance(self.chunk, DocumentChunk):
            raise TypeError("chunk must be a DocumentChunk")

        if not isinstance(self.embedding, Embedding):
            raise TypeError("embedding must be an Embedding")
