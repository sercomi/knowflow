from knowflow.application.ports.chunk_page_mapper import ChunkPageMapper
from knowflow.application.ports.document_chunker import DocumentChunker
from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.extracted_document import ExtractedDocument


class DocumentChunkingService:
    def __init__(
        self,
        *,
        chunker: DocumentChunker,
        page_mapper: ChunkPageMapper,
        config: ChunkingConfig,
    ) -> None:
        self._chunker = chunker
        self._page_mapper = page_mapper
        self._config = config

    def chunk(
        self,
        document: ExtractedDocument,
    ) -> tuple[DocumentChunk, ...]:
        chunks = self._chunker.chunk(
            text=document.text,
            config=self._config,
        )

        return self._page_mapper.map_pages(
            chunks=chunks,
            pages=document.pages,
        )
