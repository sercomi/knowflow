from knowflow.application.services.chunk_page_mapper import DefaultChunkPageMapper
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.extracted_page import ExtractedPage


def test_maps_chunk_to_single_page() -> None:
    mapper = DefaultChunkPageMapper()
    content = "First page content"

    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )
    pages = (ExtractedPage(page_number=1, text="First page content"),)

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1,)


def test_maps_chunk_spanning_multiple_pages() -> None:
    mapper = DefaultChunkPageMapper()
    content = "First page\n\nSecond page"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )
    pages = (
        ExtractedPage(page_number=1, text="First page"),
        ExtractedPage(page_number=2, text="Second page"),
    )

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1, 2)


def test_maps_chunks_to_their_respective_pages() -> None:
    mapper = DefaultChunkPageMapper()
    first_content = "First page"
    second_content = "Second page"

    chunks = (
        DocumentChunk(
            content=first_content,
            chunk_index=0,
            start_char=0,
            end_char=len(first_content),
            page_numbers=(),
        ),
        DocumentChunk(
            content=second_content,
            chunk_index=1,
            start_char=12,
            end_char=12 + len(second_content),
            page_numbers=(),
        ),
    )
    pages = (
        ExtractedPage(page_number=1, text=first_content),
        ExtractedPage(page_number=2, text=second_content),
    )

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1,)
    assert result[1].page_numbers == (2,)


def test_maps_chunk_intersecting_page_boundary() -> None:
    mapper = DefaultChunkPageMapper()
    content = "page\n\nSecond"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=5,
            end_char=5 + len(content),
            page_numbers=(),
        ),
    )
    pages = (
        ExtractedPage(page_number=1, text="First page"),
        ExtractedPage(page_number=2, text="Second page"),
    )

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1, 2)


def test_does_not_assign_empty_pages() -> None:
    mapper = DefaultChunkPageMapper()
    content = "First page"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )
    pages = (
        ExtractedPage(page_number=1, text="First page"),
        ExtractedPage(page_number=2, text=""),
        ExtractedPage(page_number=3, text="Third page"),
    )

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1,)


def test_returns_original_chunks_when_no_pages_exist() -> None:
    mapper = DefaultChunkPageMapper()
    content = "Plain text"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )

    result = mapper.map_pages(chunks=chunks, pages=())

    assert result == chunks
    assert result is chunks


def test_preserves_chunk_metadata() -> None:
    mapper = DefaultChunkPageMapper()
    content = "First page"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=3,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )
    pages = (ExtractedPage(page_number=1, text=content),)

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].content == chunks[0].content
    assert result[0].chunk_index == chunks[0].chunk_index
    assert result[0].start_char == chunks[0].start_char
    assert result[0].end_char == chunks[0].end_char
    assert result[0].page_numbers == (1,)


def test_does_not_modify_original_chunks() -> None:
    mapper = DefaultChunkPageMapper()
    content = "First page"
    chunks = (
        DocumentChunk(
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
            page_numbers=(),
        ),
    )
    pages = (ExtractedPage(page_number=1, text=content),)

    mapper.map_pages(chunks=chunks, pages=pages)

    assert chunks[0].page_numbers == ()


def test_maps_pages_correctly_when_an_empty_page_exists() -> None:
    mapper = DefaultChunkPageMapper()

    text = "First page\n\n\n\nThird page"

    chunks = (
        DocumentChunk(
            content="First page",
            chunk_index=0,
            start_char=0,
            end_char=10,
            page_numbers=(),
        ),
        DocumentChunk(
            content="Third page",
            chunk_index=1,
            start_char=14,
            end_char=len(text),
            page_numbers=(),
        ),
    )

    pages = (
        ExtractedPage(page_number=1, text="First page\n"),
        ExtractedPage(page_number=2, text=""),
        ExtractedPage(page_number=3, text="Third page"),
    )

    result = mapper.map_pages(chunks=chunks, pages=pages)

    assert result[0].page_numbers == (1,)
    assert result[1].page_numbers == (3,)
