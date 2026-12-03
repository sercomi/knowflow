from unittest.mock import AsyncMock

import pytest

from knowflow.application.exceptions.document_extraction import (
    DocumentExtractionError,
)
from knowflow.infrastructure.extraction.document_extractor_factory import (
    DocumentExtractorFactory,
)


@pytest.fixture
def extractors():
    return {
        "txt": AsyncMock(),
        "docx": AsyncMock(),
        "pdf": AsyncMock(),
    }


@pytest.fixture
def factory(extractors) -> DocumentExtractorFactory:
    return DocumentExtractorFactory(
        txt_extractor=extractors["txt"],
        docx_extractor=extractors["docx"],
        pdf_extractor=extractors["pdf"],
    )


@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        ("text/plain", "txt"),
        (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
        ("application/pdf", "pdf"),
    ],
)
def test_get_extractor_returns_correct_extractor(
    factory: DocumentExtractorFactory,
    extractors,
    content_type: str,
    expected: str,
) -> None:
    result = factory.get_extractor(content_type)

    assert result is extractors[expected]


def test_get_extractor_unsupported_content_type_raises_error(
    factory: DocumentExtractorFactory,
) -> None:
    with pytest.raises(
        DocumentExtractionError,
        match="Unsupported document content type",
    ):
        factory.get_extractor("application/unsupported")
