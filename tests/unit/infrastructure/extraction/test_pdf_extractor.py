import pymupdf
import pytest

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage
from knowflow.infrastructure.extraction.pdf_extractor import PdfDocumentExtractor


@pytest.fixture
def extractor() -> PdfDocumentExtractor:
    return PdfDocumentExtractor()


def create_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()

    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    content = document.tobytes()
    document.close()

    return content


@pytest.mark.asyncio
async def test_extract_valid_pdf_returns_extracted_document(
    extractor: PdfDocumentExtractor,
) -> None:
    content = create_pdf(["First page", "Second page"])

    result = await extractor.extract(
        content=content,
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert isinstance(result, ExtractedDocument)
    assert result.text == "First page\n\n\nSecond page\n"
    assert result.source_filename == "document.pdf"
    assert result.content_type == "application/pdf"
    assert result.extraction_method == "pymupdf"
    assert result.character_count == len(result.text)
    assert result.extracted_at.tzinfo is not None


@pytest.mark.asyncio
async def test_extract_preserves_page_numbers(
    extractor: PdfDocumentExtractor,
) -> None:
    content = create_pdf(["First page", "Second page", "Third page"])

    result = await extractor.extract(
        content=content,
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert result.pages == (
        ExtractedPage(page_number=1, text="First page\n"),
        ExtractedPage(page_number=2, text="Second page\n"),
        ExtractedPage(page_number=3, text="Third page\n"),
    )


@pytest.mark.asyncio
async def test_extract_preserves_pages_without_text(
    extractor: PdfDocumentExtractor,
) -> None:
    content = create_pdf(["First page", "", "Third page"])

    result = await extractor.extract(
        content=content,
        filename="document.pdf",
        content_type="application/pdf",
    )

    assert len(result.pages) == 3
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert result.pages[1].text == ""
    assert result.pages[2].page_number == 3


@pytest.mark.asyncio
async def test_extract_invalid_pdf_raises_error(
    extractor: PdfDocumentExtractor,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="Unable to extract content",
    ):
        await extractor.extract(
            content=b"not a valid PDF",
            filename="invalid.pdf",
            content_type="application/pdf",
        )


@pytest.mark.asyncio
async def test_extract_pdf_without_text_raises_error(
    extractor: PdfDocumentExtractor,
) -> None:
    content = create_pdf(["", "   "])

    with pytest.raises(
        DocumentExtractionError,
        match="does not contain extractable text",
    ):
        await extractor.extract(
            content=content,
            filename="empty.pdf",
            content_type="application/pdf",
        )
