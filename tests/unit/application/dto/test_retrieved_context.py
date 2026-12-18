from uuid import uuid4

import pytest

from knowflow.application.dto.retrieved_context import RetrievedContext


def create_retrieved_context(**overrides: object) -> RetrievedContext:
    values: dict[str, object] = {
        "evidence_id": "E1",
        "document_id": uuid4(),
        "document_version_id": uuid4(),
        "chunk_id": uuid4(),
        "chunk_index": 0,
        "content": "Python is a programming language.",
        "page_numbers": (1, 2),
        "start_char": 0,
        "end_char": 34,
        "score": 0.95,
    }
    values.update(overrides)
    return RetrievedContext(**values)  # type: ignore[arg-type]


def test_create_retrieved_context() -> None:
    context = create_retrieved_context()

    assert context.evidence_id == "E1"
    assert context.chunk_id is not None
    assert context.chunk_index == 0
    assert context.content == "Python is a programming language."
    assert context.page_numbers == (1, 2)
    assert context.start_char == 0
    assert context.end_char == 34
    assert context.score == 0.95


@pytest.mark.parametrize("evidence_id", ["", " ", "   "])
def test_retrieved_context_rejects_empty_evidence_id(
    evidence_id: str,
) -> None:
    with pytest.raises(ValueError, match="evidence_id"):
        create_retrieved_context(evidence_id=evidence_id)


def test_retrieved_context_rejects_negative_chunk_index() -> None:
    with pytest.raises(ValueError, match="chunk_index"):
        create_retrieved_context(chunk_index=-1)


@pytest.mark.parametrize("content", ["", " ", "   "])
def test_retrieved_context_rejects_empty_content(content: str) -> None:
    with pytest.raises(ValueError, match="content"):
        create_retrieved_context(content=content)


def test_retrieved_context_rejects_negative_start_char() -> None:
    with pytest.raises(ValueError, match="start_char"):
        create_retrieved_context(start_char=-1)


@pytest.mark.parametrize(
    ("start_char", "end_char"),
    [(0, 0), (100, 50), (100, 100)],
)
def test_retrieved_context_rejects_invalid_character_range(
    start_char: int,
    end_char: int,
) -> None:
    with pytest.raises(ValueError, match="end_char"):
        create_retrieved_context(
            start_char=start_char,
            end_char=end_char,
        )


@pytest.mark.parametrize("page_numbers", [(0,), (-1,), (1, 0)])
def test_retrieved_context_rejects_invalid_page_numbers(
    page_numbers: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="page_numbers"):
        create_retrieved_context(page_numbers=page_numbers)


def test_retrieved_context_allows_empty_page_numbers() -> None:
    context = create_retrieved_context(page_numbers=())

    assert context.page_numbers == ()


def test_retrieved_context_is_immutable() -> None:
    context = create_retrieved_context()

    with pytest.raises(AttributeError):
        context.evidence_id = "E2"  # type: ignore[misc]
