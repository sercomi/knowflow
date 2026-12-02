from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from knowflow.application.validators.document_file_validator import (
    DocumentFileValidator,
)


@pytest.fixture
def validator() -> DocumentFileValidator:
    return DocumentFileValidator(max_size_bytes=1024)


def make_docx() -> bytes:
    buffer = BytesIO()

    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            "</Types>",
        )
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<document xmlns="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>',
        )

    return buffer.getvalue()


def make_pdf() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog >>\n"
        b"endobj\n"
        b"trailer\n"
        b"<< /Root 1 0 R >>\n"
        b"%%EOF"
    )


def test_valid_pdf(validator: DocumentFileValidator) -> None:
    result = validator.validate(
        filename="document.pdf",
        content=make_pdf(),
    )

    assert result.content_type == "application/pdf"


def test_valid_txt(validator: DocumentFileValidator) -> None:
    result = validator.validate(
        filename="document.txt",
        content=b"Contenido de prueba UTF-8",
    )

    assert result.content_type == "text/plain"


def test_valid_docx(validator: DocumentFileValidator) -> None:
    result = validator.validate(
        filename="document.docx",
        content=make_docx(),
    )

    assert result.content_type == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


def test_extension_is_case_insensitive(
    validator: DocumentFileValidator,
) -> None:
    result = validator.validate(
        filename="DOCUMENT.PDF",
        content=make_pdf(),
    )

    assert result.content_type == "application/pdf"


@pytest.mark.parametrize(
    "filename",
    [
        "document.exe",
        "document.doc",
        "document",
        "document.pdf.exe",
    ],
)
def test_unsupported_extension(
    validator: DocumentFileValidator,
    filename: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported document extension"):
        validator.validate(filename=filename, content=b"content")


def test_empty_file(validator: DocumentFileValidator) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        validator.validate(filename="document.txt", content=b"")


def test_file_exceeds_maximum_size(
    validator: DocumentFileValidator,
) -> None:
    content = b"a" * 1025

    with pytest.raises(ValueError, match="maximum allowed size"):
        validator.validate(filename="document.txt", content=content)


def test_file_at_maximum_size(
    validator: DocumentFileValidator,
) -> None:
    content = b"a" * 1024

    result = validator.validate(
        filename="document.txt",
        content=content,
    )

    assert result.content_type == "text/plain"


def test_invalid_pdf_content(
    validator: DocumentFileValidator,
) -> None:
    with pytest.raises(ValueError, match="Invalid PDF"):
        validator.validate(
            filename="document.pdf",
            content=b"This is not a PDF file",
        )


def test_pdf_without_valid_signature(
    validator: DocumentFileValidator,
) -> None:
    with pytest.raises(ValueError, match="Invalid PDF"):
        validator.validate(
            filename="document.pdf",
            content=b"Not a PDF document",
        )


def test_txt_with_binary_content(
    validator: DocumentFileValidator,
) -> None:
    with pytest.raises(ValueError, match="Invalid text file"):
        validator.validate(
            filename="document.txt",
            content=b"\xff\xfe\xfa\xfb",
        )


def test_txt_with_null_bytes(
    validator: DocumentFileValidator,
) -> None:
    with pytest.raises(ValueError, match="null bytes"):
        validator.validate(
            filename="document.txt",
            content=b"hello\x00world",
        )


def test_invalid_docx_archive(
    validator: DocumentFileValidator,
) -> None:
    with pytest.raises(ValueError, match="Invalid DOCX"):
        validator.validate(
            filename="document.docx",
            content=b"not a zip archive",
        )


def test_zip_without_docx_structure(
    validator: DocumentFileValidator,
) -> None:
    buffer = BytesIO()

    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("readme.txt", "Not a DOCX")

    with pytest.raises(ValueError, match="Invalid DOCX structure"):
        validator.validate(
            filename="document.docx",
            content=buffer.getvalue(),
        )


def test_invalid_maximum_size() -> None:
    with pytest.raises(
        ValueError,
        match="Maximum file size must be greater than zero",
    ):
        DocumentFileValidator(max_size_bytes=0)


def test_negative_maximum_size() -> None:
    with pytest.raises(
        ValueError,
        match="Maximum file size must be greater than zero",
    ):
        DocumentFileValidator(max_size_bytes=-1)
