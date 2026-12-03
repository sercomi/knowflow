import pytest

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.infrastructure.extraction.txt_extractor import TxtDocumentExtractor


@pytest.fixture
def extractor() -> TxtDocumentExtractor:
    return TxtDocumentExtractor()


@pytest.mark.asyncio
async def test_extract_valid_utf8_returns_extracted_document(
    extractor: TxtDocumentExtractor,
) -> None:
    content = b"Contenido de prueba"

    result = await extractor.extract(
        content=content,
        filename="document.txt",
        content_type="text/plain",
    )

    assert isinstance(result, ExtractedDocument)
    assert result.text == "Contenido de prueba"
    assert result.pages == ()
    assert result.source_filename == "document.txt"
    assert result.content_type == "text/plain"
    assert result.extraction_method == "utf-8"
    assert result.character_count == len("Contenido de prueba")
    assert result.extracted_at.tzinfo is not None


@pytest.mark.asyncio
async def test_extract_utf8_bom_removes_bom(
    extractor: TxtDocumentExtractor,
) -> None:
    content = b"\xef\xbb\xbfContenido con BOM"

    result = await extractor.extract(
        content=content,
        filename="document.txt",
        content_type="text/plain",
    )

    assert result.text == "Contenido con BOM"
    assert not result.text.startswith("\ufeff")
    assert result.character_count == len("Contenido con BOM")


@pytest.mark.asyncio
async def test_extract_invalid_utf8_raises_error(
    extractor: TxtDocumentExtractor,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="valid UTF-8",
    ):
        await extractor.extract(
            content=b"\xff\xfe\xfa",
            filename="document.txt",
            content_type="text/plain",
        )


@pytest.mark.asyncio
async def test_extract_empty_content_raises_error(
    extractor: TxtDocumentExtractor,
) -> None:
    with pytest.raises(DocumentExtractionError, match="cannot be empty"):
        await extractor.extract(
            content=b"",
            filename="document.txt",
            content_type="text/plain",
        )


@pytest.mark.asyncio
async def test_extract_whitespace_content_raises_error(
    extractor: TxtDocumentExtractor,
) -> None:
    with pytest.raises(DocumentExtractionError, match="cannot be empty"):
        await extractor.extract(
            content=b"   \n\t  ",
            filename="document.txt",
            content_type="text/plain",
        )
