from uuid import uuid4

import pytest

from knowflow.application.dto.citation import Citation


def test_create_citation() -> None:
    document_id = uuid4()
    document_version_id = uuid4()

    citation = Citation(
        evidence_id="E1",
        document_id=document_id,
        document_version_id=document_version_id,
        chunk_index=0,
        content="Example citation content",
        page_numbers=(1, 2),
        start_char=0,
        end_char=150,
    )

    assert citation.evidence_id == "E1"
    assert citation.document_id == document_id
    assert citation.document_version_id == document_version_id
    assert citation.chunk_index == 0
    assert citation.page_numbers == (1, 2)
    assert citation.start_char == 0
    assert citation.end_char == 150


@pytest.mark.parametrize("evidence_id", ["", " ", "   "])
def test_citation_rejects_empty_evidence_id(evidence_id: str) -> None:
    with pytest.raises(ValueError, match="evidence_id must not be empty"):
        Citation(
            evidence_id=evidence_id,
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=0,
            content="Example citation content",
            page_numbers=(1,),
            start_char=0,
            end_char=100,
        )


def test_citation_rejects_negative_chunk_index() -> None:
    with pytest.raises(ValueError, match="chunk_index"):
        Citation(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=-1,
            content="Example citation content",
            page_numbers=(1,),
            start_char=0,
            end_char=100,
        )


def test_citation_rejects_negative_start_char() -> None:
    with pytest.raises(ValueError, match="start_char"):
        Citation(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=0,
            content="Example citation content",
            page_numbers=(1,),
            start_char=-1,
            end_char=100,
        )


@pytest.mark.parametrize(
    ("start_char", "end_char"),
    [(0, 0), (100, 50), (100, 100)],
)
def test_citation_rejects_invalid_character_range(
    start_char: int,
    end_char: int,
) -> None:
    with pytest.raises(ValueError, match="end_char"):
        Citation(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=0,
            content="Example citation content",
            page_numbers=(1,),
            start_char=start_char,
            end_char=end_char,
        )


@pytest.mark.parametrize("page_numbers", [(0,), (-1,), (1, 0)])
def test_citation_rejects_invalid_page_numbers(
    page_numbers: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="page_numbers"):
        Citation(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=0,
            content="Example citation content",
            page_numbers=page_numbers,
            start_char=0,
            end_char=100,
        )


def test_citation_allows_empty_page_numbers() -> None:
    citation = Citation(
        evidence_id="E1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_index=0,
        content="Example citation content",
        page_numbers=(),
        start_char=0,
        end_char=100,
    )

    assert citation.page_numbers == ()


def test_citation_is_immutable() -> None:
    citation = Citation(
        evidence_id="E1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_index=0,
        content="Example citation content",
        page_numbers=(1,),
        start_char=0,
        end_char=100,
    )

    with pytest.raises(AttributeError):
        citation.evidence_id = "E2"  # type: ignore[misc]


@pytest.mark.parametrize("content", ["", " ", "   "])
def test_citation_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content"):
        Citation(
            evidence_id="E1",
            document_id=uuid4(),
            document_version_id=uuid4(),
            chunk_index=0,
            content=content,
            page_numbers=(1,),
            start_char=0,
            end_char=100,
        )
