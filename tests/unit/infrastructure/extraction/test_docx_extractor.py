from io import BytesIO

import pytest
from docx import Document

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.infrastructure.extraction.docx_extractor import (
    DocxDocumentExtractor,
)


@pytest.fixture
def extractor() -> DocxDocumentExtractor:
    return DocxDocumentExtractor()


def create_docx(paragraphs: list[str]) -> bytes:
    document = Document()

    for paragraph in paragraphs:
        document.add_paragraph(paragraph)

    buffer = BytesIO()
    document.save(buffer)

    return buffer.getvalue()


@pytest.mark.asyncio
async def test_extract_valid_docx_returns_extracted_document(
    extractor: DocxDocumentExtractor,
) -> None:
    content = create_docx(["Primer párrafo", "Segundo párrafo"])

    result = await extractor.extract(
        content=content,
        filename="document.docx",
        content_type=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
    )

    assert isinstance(result, ExtractedDocument)
    assert result.text == "Primer párrafo\nSegundo párrafo"
    assert result.pages == ()
    assert result.source_filename == "document.docx"
    assert result.extraction_method == "python-docx"
    assert result.character_count == len(result.text)
    assert result.extracted_at.tzinfo is not None


@pytest.mark.asyncio
async def test_extract_ignores_empty_paragraphs(
    extractor: DocxDocumentExtractor,
) -> None:
    content = create_docx(["Primer párrafo", "", "   ", "Segundo párrafo"])

    result = await extractor.extract(
        content=content,
        filename="document.docx",
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert result.text == "Primer párrafo\nSegundo párrafo"


@pytest.mark.asyncio
async def test_extract_invalid_docx_raises_error(
    extractor: DocxDocumentExtractor,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="Unable to extract content",
    ):
        await extractor.extract(
            content=b"not a valid docx",
            filename="invalid.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


@pytest.mark.asyncio
async def test_extract_empty_docx_raises_error(
    extractor: DocxDocumentExtractor,
) -> None:
    content = create_docx([])

    with pytest.raises(
        DocumentExtractionError,
        match="does not contain extractable text",
    ):
        await extractor.extract(
            content=content,
            filename="empty.docx",
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
