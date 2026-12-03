from dataclasses import replace
from datetime import UTC, datetime

import pytest

from knowflow.domain.value_objects.extracted_document import ExtractedDocument
from knowflow.domain.value_objects.extracted_page import ExtractedPage


@pytest.fixture
def extracted_document() -> ExtractedDocument:
    text = "Extracted document content"

    return ExtractedDocument(
        text=text,
        pages=(ExtractedPage(page_number=1, text=text),),
        source_filename="document.pdf",
        content_type="application/pdf",
        extraction_method="pymupdf",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )


def test_create_extracted_document(extracted_document):
    assert extracted_document.text == "Extracted document content"
    assert extracted_document.source_filename == "document.pdf"
    assert extracted_document.content_type == "application/pdf"
    assert extracted_document.extraction_method == "pymupdf"
    assert extracted_document.character_count == len(extracted_document.text)
    assert len(extracted_document.pages) == 1


def test_extracted_document_allows_empty_pages():
    text = "Plain text content"

    document = ExtractedDocument(
        text=text,
        pages=(),
        source_filename="document.txt",
        content_type="text/plain",
        extraction_method="utf-8",
        extracted_at=datetime.now(UTC),
        character_count=len(text),
    )

    assert document.pages == ()


def test_extracted_document_rejects_empty_text():
    with pytest.raises(ValueError, match="Extracted text cannot be empty"):
        ExtractedDocument(
            text="   ",
            pages=(),
            source_filename="document.txt",
            content_type="text/plain",
            extraction_method="utf-8",
            extracted_at=datetime.now(UTC),
            character_count=3,
        )


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("source_filename", " ", "Source filename cannot be empty"),
        ("content_type", "", "Content type cannot be empty"),
    ],
)
def test_extracted_document_rejects_empty_metadata(
    extracted_document,
    field,
    value,
    error,
):
    with pytest.raises(ValueError, match=error):
        replace(extracted_document, **{field: value})


def test_extracted_document_rejects_naive_datetime():
    with pytest.raises(
        ValueError,
        match="Extracted timestamp must be timezone-aware",
    ):
        ExtractedDocument(
            text="Content",
            pages=(),
            source_filename="document.txt",
            content_type="text/plain",
            extraction_method="utf-8",
            extracted_at=datetime(2026, 12, 3),
            character_count=7,
        )


def test_extracted_document_rejects_incorrect_character_count():
    with pytest.raises(
        ValueError,
        match="Character count does not match extracted text",
    ):
        ExtractedDocument(
            text="Content",
            pages=(),
            source_filename="document.txt",
            content_type="text/plain",
            extraction_method="utf-8",
            extracted_at=datetime.now(UTC),
            character_count=100,
        )


def test_extracted_document_is_immutable(extracted_document):
    with pytest.raises(AttributeError):
        extracted_document.text = "Modified content"  # type: ignore[misc]
