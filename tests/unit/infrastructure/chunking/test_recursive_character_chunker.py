import pytest

from knowflow.domain.value_objects.chunking_config import ChunkingConfig
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.infrastructure.chunking.recursive_character_chunker import (
    RecursiveCharacterDocumentChunker,
)


@pytest.fixture
def chunker() -> RecursiveCharacterDocumentChunker:
    return RecursiveCharacterDocumentChunker()


def test_chunker_returns_empty_tuple_for_empty_text(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    assert chunker.chunk("", ChunkingConfig()) == ()


def test_chunker_returns_empty_tuple_for_whitespace(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    assert chunker.chunk("   \n\t  ", ChunkingConfig()) == ()


def test_chunker_returns_single_chunk_when_text_fits(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "This is a short document."

    chunks = chunker.chunk(text, ChunkingConfig())

    assert len(chunks) == 1
    assert chunks[0] == DocumentChunk(
        content=text,
        chunk_index=0,
        start_char=0,
        end_char=len(text),
        page_numbers=(),
    )


def test_chunker_splits_text_at_maximum_size(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "abcdefghij"

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=4, chunk_overlap=0),
    )

    assert [chunk.content for chunk in chunks] == [
        "abcd",
        "efgh",
        "ij",
    ]
    assert all(len(chunk.content) <= 4 for chunk in chunks)


def test_chunker_applies_overlap(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "abcdefghij"

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=5, chunk_overlap=2),
    )

    assert [chunk.content for chunk in chunks] == [
        "abcde",
        "defgh",
        "ghij",
    ]

    assert chunks[0].end_char - chunks[1].start_char == 2
    assert chunks[1].end_char - chunks[2].start_char == 2


def test_chunker_preserves_exact_character_offsets(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "abcdefghij"

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=5, chunk_overlap=2),
    )

    for chunk in chunks:
        assert chunk.content == text[chunk.start_char : chunk.end_char]


def test_chunker_assigns_sequential_indexes(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    chunks = chunker.chunk(
        "abcdefghij",
        ChunkingConfig(chunk_size=4, chunk_overlap=0),
    )

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_chunker_prefers_paragraph_separators(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "First paragraph.\n\nSecond paragraph."

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=25, chunk_overlap=0),
    )

    assert chunks[0].content == "First paragraph.\n\n"
    assert chunks[0].content == text[chunks[0].start_char : chunks[0].end_char]


def test_chunker_prefers_newline_separators(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "First line\nSecond line\nThird line"

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=20, chunk_overlap=0),
    )

    assert chunks[0].content == "First line\n"
    assert chunks[0].content == text[chunks[0].start_char : chunks[0].end_char]


def test_chunker_falls_back_to_character_splitting(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "abcdefghij"

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=3, chunk_overlap=0),
    )

    assert [chunk.content for chunk in chunks] == [
        "abc",
        "def",
        "ghi",
        "j",
    ]


def test_chunker_preserves_page_numbers_as_empty_tuple(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    chunks = chunker.chunk(
        "Some text",
        ChunkingConfig(),
    )

    assert chunks[0].page_numbers == ()


# Evitar chunks excesivamente pequeños por separadores próximos al inicio
def test_chunker_does_not_split_too_early(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "A\n\n" + ("B" * 30)

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=20, chunk_overlap=5),
    )

    assert all(len(chunk.content) <= 20 for chunk in chunks)
    assert chunks[0].end_char > 3


# Conservar todo el contenido
def test_chunker_preserves_all_original_content(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = (
        "First paragraph with some content.\n\n"
        "Second paragraph with additional content.\n\n"
        "Third paragraph with more content."
    )

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=30, chunk_overlap=10),
    )

    reconstructed = chunks[0].content + "".join(
        chunk.content[chunks[index - 1].end_char - chunk.start_char :]
        for index, chunk in enumerate(chunks)
        if index > 0
    )

    assert reconstructed == text


# Comprobar que no hay huecos entre intervalos
def test_chunker_has_no_gaps_between_chunks(
    chunker: RecursiveCharacterDocumentChunker,
) -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

    chunks = chunker.chunk(
        text,
        ChunkingConfig(chunk_size=20, chunk_overlap=5),
    )

    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.start_char <= previous.end_char
        assert current.start_char > previous.start_char
