from typing import Protocol

from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.extracted_page import ExtractedPage


class ChunkPageMapper(Protocol):
    def map_pages(
        self,
        *,
        chunks: tuple[DocumentChunk, ...],
        pages: tuple[ExtractedPage, ...],
    ) -> tuple[DocumentChunk, ...]: ...
