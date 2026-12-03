from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from knowflow.application.services.document_processing_service import (
    DocumentProcessingService,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage


@pytest.fixture
def extracted_document() -> ExtractedDocument:
    text = "  First page  \n\n  Second page  "

    return ExtractedDocument(
        text=text,
        pages=(
            ExtractedPage(page_number=1, text="  First page  "),
            ExtractedPage(page_number=2, text="  Second page  "),
        ),
        source_filename="document.pdf",
        content_type="application/pdf",
        extraction_method="pymupdf",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )


@pytest.fixture
def extractor():
    extractor = AsyncMock()
    extractor.extract.return_value = None
    return extractor


@pytest.fixture
def extractor_resolver(extractor):
    resolver = Mock()
    resolver.get_extractor.return_value = extractor
    return resolver


@pytest.fixture
def text_normalizer():
    normalizer = Mock()

    def normalize(text: str) -> str:
        return text.strip()

    normalizer.normalize.side_effect = normalize
    return normalizer


@pytest.fixture
def service(extractor_resolver, text_normalizer):
    return DocumentProcessingService(
        extractor_resolver=extractor_resolver,
        text_normalizer=text_normalizer,
    )


@pytest.mark.asyncio
async def test_process_extracts_and_normalizes_pdf(
    service,
    extractor,
    extractor_resolver,
    extracted_document,
) -> None:
    extractor.extract.return_value = extracted_document

    result = await service.process(
        content=b"pdf content",
        filename="document.pdf",
        content_type="application/pdf",
    )

    extractor_resolver.get_extractor.assert_called_once_with("application/pdf")
    extractor.extract.assert_awaited_once_with(
        content=b"pdf content",
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert result.text == "First page\n\nSecond page"
    assert result.pages == (
        ExtractedPage(page_number=1, text="First page"),
        ExtractedPage(page_number=2, text="Second page"),
    )
    assert result.character_count == len(result.text)
    assert result.source_filename == extracted_document.source_filename
    assert result.extraction_method == extracted_document.extraction_method


@pytest.mark.asyncio
async def test_process_normalizes_text_without_pages(
    service,
    extractor,
    extracted_document,
) -> None:
    extracted_document_without_pages = ExtractedDocument(
        text="  Plain text document  ",
        pages=(),
        source_filename="document.txt",
        content_type="text/plain",
        extraction_method="utf-8",
        extracted_at=datetime.now(UTC),
        character_count=len("  Plain text document  "),
    )

    extractor.extract.return_value = extracted_document_without_pages

    result = await service.process(
        content=b"text content",
        filename="document.txt",
        content_type="text/plain",
    )

    assert result.text == "Plain text document"
    assert result.pages == ()
    assert result.character_count == len(result.text)


@pytest.mark.asyncio
async def test_process_preserves_empty_pages(
    service,
    extractor,
    extracted_document,
) -> None:
    document_with_empty_page = ExtractedDocument(
        text="First page\n\n\n\nThird page",
        pages=(
            ExtractedPage(page_number=1, text="First page"),
            ExtractedPage(page_number=2, text="   "),
            ExtractedPage(page_number=3, text="Third page"),
        ),
        source_filename="document.pdf",
        content_type="application/pdf",
        extraction_method="pymupdf",
        extracted_at=datetime.now(UTC),
        character_count=len("First page\n\n\n\nThird page"),
    )

    extractor.extract.return_value = document_with_empty_page

    result = await service.process(
        content=b"pdf content",
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert len(result.pages) == 3
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert result.pages[1].text == ""
    assert result.pages[2].page_number == 3


@pytest.mark.asyncio
async def test_process_preserves_extraction_metadata(
    service,
    extractor,
    extracted_document,
) -> None:
    extractor.extract.return_value = extracted_document

    result = await service.process(
        content=b"pdf content",
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert result.source_filename == extracted_document.source_filename
    assert result.content_type == extracted_document.content_type
    assert result.extraction_method == extracted_document.extraction_method
    assert result.extracted_at == extracted_document.extracted_at


@pytest.mark.asyncio
async def test_process_does_not_modify_original_document(
    service,
    extractor,
    extracted_document,
) -> None:
    extractor.extract.return_value = extracted_document

    await service.process(
        content=b"pdf content",
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert extracted_document.text == "  First page  \n\n  Second page  "
    assert extracted_document.pages[0].text == "  First page  "
