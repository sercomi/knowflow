from typing import Protocol

from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.domain.value_objects.document_chunk import DocumentChunk


class DocumentChunker(Protocol):
    def chunk(
        self,
        text: str,
        config: ChunkingConfig,
    ) -> tuple[DocumentChunk, ...]: ...
