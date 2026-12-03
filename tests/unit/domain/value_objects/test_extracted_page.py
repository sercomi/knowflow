import pytest

from knowflow.domain.value_objects.extracted_page import ExtractedPage


def test_create_extracted_page():
    page = ExtractedPage(
        page_number=1,
        text="Extracted page content",
    )

    assert page.page_number == 1
    assert page.text == "Extracted page content"


def test_extracted_page_rejects_zero_page_number():
    with pytest.raises(
        ValueError,
        match="Page number must be greater than zero",
    ):
        ExtractedPage(
            page_number=0,
            text="Content",
        )


def test_extracted_page_rejects_negative_page_number():
    with pytest.raises(
        ValueError,
        match="Page number must be greater than zero",
    ):
        ExtractedPage(
            page_number=-1,
            text="Content",
        )


def test_extracted_page_is_immutable():
    page = ExtractedPage(
        page_number=1,
        text="Content",
    )

    with pytest.raises(AttributeError):
        page.page_number = 2  # type: ignore[misc]
