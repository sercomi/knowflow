from dataclasses import FrozenInstanceError

import pytest

from knowflow.domain.value_objects.document_chunk import DocumentChunk


@pytest.fixture
def chunk() -> DocumentChunk:
    return DocumentChunk(
        content="This is a test chunk.",
        chunk_index=0,
        start_char=0,
        end_char=21,
        page_numbers=(1, 2),
    )


def test_document_chunk_is_created(chunk: DocumentChunk) -> None:
    assert chunk.content == "This is a test chunk."
    assert chunk.chunk_index == 0
    assert chunk.start_char == 0
    assert chunk.end_char == 21
    assert chunk.page_numbers == (1, 2)


def test_document_chunk_allows_empty_page_numbers() -> None:
    chunk = DocumentChunk(
        content="Plain text",
        chunk_index=0,
        start_char=0,
        end_char=10,
        page_numbers=(),
    )

    assert chunk.page_numbers == ()


@pytest.mark.parametrize("chunk_index", [-1, -10])
def test_document_chunk_rejects_negative_index(chunk_index: int) -> None:
    with pytest.raises(ValueError, match="Chunk index"):
        DocumentChunk(
            content="Test",
            chunk_index=chunk_index,
            start_char=0,
            end_char=4,
            page_numbers=(),
        )


def test_document_chunk_rejects_negative_start_char() -> None:
    with pytest.raises(ValueError, match="Start character"):
        DocumentChunk(
            content="Test",
            chunk_index=0,
            start_char=-1,
            end_char=3,
            page_numbers=(),
        )


@pytest.mark.parametrize("end_char", [0, -1])
def test_document_chunk_rejects_invalid_end_char(end_char: int) -> None:
    with pytest.raises(ValueError, match="End character"):
        DocumentChunk(
            content="Test",
            chunk_index=0,
            start_char=0,
            end_char=end_char,
            page_numbers=(),
        )


def test_document_chunk_rejects_mismatched_content_length() -> None:
    with pytest.raises(ValueError, match="content length"):
        DocumentChunk(
            content="Test",
            chunk_index=0,
            start_char=0,
            end_char=5,
            page_numbers=(),
        )


@pytest.mark.parametrize("content", ["", "   ", "\n\t"])
def test_document_chunk_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content cannot be empty"):
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        )


def test_document_chunk_rejects_invalid_page_number() -> None:
    with pytest.raises(ValueError, match="Page numbers"):
        DocumentChunk(
            content="Test",
            chunk_index=0,
            start_char=0,
            end_char=4,
            page_numbers=(0,),
        )


@pytest.mark.parametrize("page_numbers", [(2, 1), (1, 1)])
def test_document_chunk_rejects_unsorted_or_duplicate_pages(
    page_numbers: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="unique and ordered"):
        DocumentChunk(
            content="Test",
            chunk_index=0,
            start_char=0,
            end_char=4,
            page_numbers=page_numbers,
        )


def test_document_chunk_is_immutable(chunk: DocumentChunk) -> None:
    with pytest.raises(FrozenInstanceError):
        chunk.content = "Modified content"  # type: ignore[misc]
