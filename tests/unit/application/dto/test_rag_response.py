from uuid import uuid4

import pytest

from knowflow.application.dto.citation import Citation
from knowflow.application.dto.rag_response import RAGResponse


@pytest.fixture
def citation() -> Citation:
    return Citation(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="Expected citation content",
        page_numbers=(1, 2),
        start_char=0,
        end_char=100,
    )


def test_create_rag_response(citation: Citation) -> None:
    response = RAGResponse(
        answer="This is an answer.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=50,
        latency_ms=250,
    )

    assert response.answer == "This is an answer."
    assert response.citations == (citation,)
    assert response.input_tokens == 100
    assert response.output_tokens == 50
    assert response.latency_ms == 250


def test_create_rag_response_without_citations() -> None:
    response = RAGResponse(
        answer="This is an answer.",
        citations=(),
        input_tokens=100,
        output_tokens=50,
        latency_ms=250,
    )

    assert response.citations == ()


@pytest.mark.parametrize("answer", ["", " ", "\n\t"])
def test_reject_empty_answer(answer: str) -> None:
    with pytest.raises(ValueError, match="answer must not be empty"):
        RAGResponse(
            answer=answer,
            citations=(),
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_tokens", -1, "input_tokens"),
        ("output_tokens", -1, "output_tokens"),
        ("latency_ms", -1, "latency_ms"),
    ],
)
def test_reject_negative_metrics(
    field: str,
    value: int,
    message: str,
) -> None:
    kwargs = {
        "answer": "Valid answer",
        "citations": (),
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": 0,
    }
    kwargs[field] = value

    with pytest.raises(ValueError, match=message):
        RAGResponse(**kwargs)


def test_reject_invalid_citation() -> None:
    with pytest.raises(
        TypeError,
        match="citations must contain Citation instances",
    ):
        RAGResponse(
            answer="Valid answer",
            citations=("invalid",),  # type: ignore[arg-type]
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )


def test_rag_response_is_immutable(citation: Citation) -> None:
    response = RAGResponse(
        answer="This is an answer.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=50,
        latency_ms=250,
    )

    with pytest.raises(AttributeError):
        response.answer = "Modified answer"  # type: ignore[misc]


def test_rag_response_is_not_abstained_by_default() -> None:
    response = RAGResponse(
        answer="This is an answer.",
        citations=(),
        input_tokens=100,
        output_tokens=50,
        latency_ms=250,
    )

    assert response.abstained is False


def test_create_abstained_rag_response() -> None:
    response = RAGResponse(
        answer="There is insufficient evidence to answer.",
        citations=(),
        input_tokens=100,
        output_tokens=20,
        latency_ms=150,
        abstained=True,
    )

    assert response.abstained is True


def test_reject_invalid_abstained_value() -> None:
    with pytest.raises(TypeError, match="abstained must be a boolean"):
        RAGResponse(
            answer="This is an answer.",
            citations=(),
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            abstained="yes",  # type: ignore[arg-type]
        )
