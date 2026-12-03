import pytest

from knowflow.infrastructure.extraction.text_normalizer import (
    DefaultDocumentTextNormalizer,
)


@pytest.fixture
def normalizer() -> DefaultDocumentTextNormalizer:
    return DefaultDocumentTextNormalizer()


def test_normalize_unicode_to_nfc(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "Cafe\u0301"

    result = normalizer.normalize(text)

    assert result == "Café"


def test_normalize_windows_and_old_mac_line_endings(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "First line\r\nSecond line\rThird line"

    result = normalizer.normalize(text)

    assert result == "First line\nSecond line\nThird line"


def test_normalize_removes_control_characters(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "Hello\x00World\x07!"

    result = normalizer.normalize(text)

    assert result == "HelloWorld!"


def test_normalize_preserves_tabs_as_word_separators(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "Hello\t\tWorld"

    result = normalizer.normalize(text)

    assert result == "Hello World"


def test_normalize_reduces_excessive_spaces(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "Hello     World"

    result = normalizer.normalize(text)

    assert result == "Hello World"


def test_normalize_preserves_paragraphs(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "First paragraph\n\n\n\nSecond paragraph"

    result = normalizer.normalize(text)

    assert result == "First paragraph\n\nSecond paragraph"


def test_normalize_removes_leading_and_trailing_whitespace(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    text = "\n\n  Hello World  \n\n"

    result = normalizer.normalize(text)

    assert result == "Hello World"


def test_normalize_empty_text(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    assert normalizer.normalize("") == ""


def test_normalize_whitespace_only_text(
    normalizer: DefaultDocumentTextNormalizer,
) -> None:
    assert normalizer.normalize(" \n\t  ") == ""
