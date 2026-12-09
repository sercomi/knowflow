import pymupdf
import pytest

from knowflow.application.services.chunk_page_mapper import DefaultChunkPageMapper
from knowflow.application.services.document_chunking_service import (
    DocumentChunkingService,
)
from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.infrastructure.chunking.recursive_character_chunker import (
    RecursiveCharacterDocumentChunker,
)
from knowflow.infrastructure.extraction.pdf_extractor import PdfDocumentExtractor


def create_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()

    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    content = document.tobytes()
    document.close()

    return content


@pytest.mark.asyncio
async def test_pdf_extraction_preserves_page_traceability_with_empty_page() -> None:
    content = create_pdf(["First page", "", "Third page"])

    extractor = PdfDocumentExtractor()
    document = await extractor.extract(
        content=content,
        filename="document.pdf",
        content_type="application/pdf",
    )

    service = DocumentChunkingService(
        chunker=RecursiveCharacterDocumentChunker(),
        page_mapper=DefaultChunkPageMapper(),
        config=ChunkingConfig(chunk_size=1000, chunk_overlap=0),
    )

    chunks = service.chunk(document)

    assert len(document.pages) == 3
    assert document.pages[1].text == ""
    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.content == document.text[chunk.start_char : chunk.end_char]
    assert chunk.page_numbers == (1, 3)
