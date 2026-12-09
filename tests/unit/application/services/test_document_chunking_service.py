from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from knowflow.application.services.chunk_page_mapper import DefaultChunkPageMapper
from knowflow.application.services.document_chunking_service import (
    DocumentChunkingService,
)
from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage
from knowflow.infrastructure.chunking.recursive_character_chunker import (
    RecursiveCharacterDocumentChunker,
)


@pytest.fixture
def extracted_document() -> ExtractedDocument:
    text = "First page\n\nSecond page"

    return ExtractedDocument(
        text=text,
        pages=(
            ExtractedPage(page_number=1, text="First page"),
            ExtractedPage(page_number=2, text="Second page"),
        ),
        source_filename="document.pdf",
        content_type="application/pdf",
        extraction_method="pymupdf",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )


@pytest.fixture
def chunker() -> Mock:
    return Mock()


@pytest.fixture
def page_mapper() -> Mock:
    return Mock()


@pytest.fixture
def config() -> ChunkingConfig:
    return ChunkingConfig(chunk_size=1000, chunk_overlap=150)


@pytest.fixture
def service(
    chunker: Mock,
    page_mapper: Mock,
    config: ChunkingConfig,
) -> DocumentChunkingService:
    return DocumentChunkingService(
        chunker=chunker,
        page_mapper=page_mapper,
        config=config,
    )


def test_chunk_generates_chunks_and_maps_pages(
    service: DocumentChunkingService,
    chunker: Mock,
    page_mapper: Mock,
    config: ChunkingConfig,
    extracted_document: ExtractedDocument,
) -> None:
    chunks = (
        DocumentChunk(
            content=extracted_document.text,
            chunk_index=0,
            start_char=0,
            end_char=len(extracted_document.text),
            page_numbers=(),
        ),
    )
    mapped_chunks = (
        DocumentChunk(
            content=extracted_document.text,
            chunk_index=0,
            start_char=0,
            end_char=len(extracted_document.text),
            page_numbers=(1, 2),
        ),
    )

    chunker.chunk.return_value = chunks
    page_mapper.map_pages.return_value = mapped_chunks

    result = service.chunk(extracted_document)

    chunker.chunk.assert_called_once_with(
        text=extracted_document.text,
        config=config,
    )
    page_mapper.map_pages.assert_called_once_with(
        chunks=chunks,
        pages=extracted_document.pages,
    )
    assert result == mapped_chunks


def test_chunk_returns_empty_tuple_when_no_chunks_are_generated(
    service: DocumentChunkingService,
    chunker: Mock,
    page_mapper: Mock,
    extracted_document: ExtractedDocument,
) -> None:
    chunker.chunk.return_value = ()
    page_mapper.map_pages.return_value = ()

    result = service.chunk(extracted_document)

    assert result == ()
    page_mapper.map_pages.assert_called_once_with(
        chunks=(),
        pages=extracted_document.pages,
    )


def test_chunk_supports_documents_without_pages(
    service: DocumentChunkingService,
    chunker: Mock,
    page_mapper: Mock,
) -> None:
    text = "Plain text document"

    document = ExtractedDocument(
        text=text,
        pages=(),
        source_filename="document.txt",
        content_type="text/plain",
        extraction_method="utf-8",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )

    chunks = (
        DocumentChunk(
            content=text,
            chunk_index=0,
            start_char=0,
            end_char=len(text),
            page_numbers=(),
        ),
    )

    chunker.chunk.return_value = chunks
    page_mapper.map_pages.return_value = chunks

    result = service.chunk(document)

    assert result == chunks
    page_mapper.map_pages.assert_called_once_with(
        chunks=chunks,
        pages=(),
    )


def test_chunk_propagates_chunker_errors(
    service: DocumentChunkingService,
    chunker: Mock,
    extracted_document: ExtractedDocument,
) -> None:
    chunker.chunk.side_effect = ValueError("Chunking failed")

    with pytest.raises(ValueError, match="Chunking failed"):
        service.chunk(extracted_document)

    chunker.chunk.assert_called_once()


def test_chunk_propagates_page_mapper_errors(
    service: DocumentChunkingService,
    chunker: Mock,
    page_mapper: Mock,
    extracted_document: ExtractedDocument,
) -> None:
    chunker.chunk.return_value = ()
    page_mapper.map_pages.side_effect = ValueError("Page mapping failed")

    with pytest.raises(ValueError, match="Page mapping failed"):
        service.chunk(extracted_document)

    page_mapper.map_pages.assert_called_once()


def test_chunk_preserves_offsets_and_page_numbers(
    config: ChunkingConfig,
) -> None:
    text = "First page\n\nSecond page"

    document = ExtractedDocument(
        text=text,
        pages=(
            ExtractedPage(page_number=1, text="First page"),
            ExtractedPage(page_number=2, text="Second page"),
        ),
        source_filename="document.pdf",
        content_type="application/pdf",
        extraction_method="pymupdf",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )

    service = DocumentChunkingService(
        chunker=RecursiveCharacterDocumentChunker(),
        page_mapper=DefaultChunkPageMapper(),
        config=config,
    )

    chunks = service.chunk(document)

    assert len(chunks) == 1
    chunk = chunks[0]

    assert chunk.content == text[chunk.start_char : chunk.end_char]
    assert chunk.start_char == 0
    assert chunk.end_char == len(text)
    assert chunk.page_numbers == (1, 2)
