import pytest

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)


def test_document_extraction_error_is_exception():
    error = DocumentExtractionError("Unable to extract document")

    assert isinstance(error, Exception)
    assert str(error) == "Unable to extract document"


def test_document_extraction_error_can_be_raised():
    with pytest.raises(
        DocumentExtractionError,
        match="Unable to extract document",
    ):
        raise DocumentExtractionError("Unable to extract document")
