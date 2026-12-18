from uuid import uuid4

import pytest
from pydantic import ValidationError

from knowflow.application.dto.citation import Citation
from knowflow.presentation.api.schemas.v1.rag import (
    CitationResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)


def test_rag_query_request_success() -> None:
    request = RAGQueryRequest(query="¿Cómo funciona KnowFlow?")

    assert request.query == "¿Cómo funciona KnowFlow?"


@pytest.mark.parametrize("query", ["", " "])
def test_rag_query_request_rejects_empty_query(query: str) -> None:
    with pytest.raises(ValidationError):
        RAGQueryRequest(query=query)


def test_citation_response_success() -> None:
    citation = Citation(
        evidence_id="ev_123",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=2,
        content="a",
        page_numbers=(1, 3),
        start_char=10,
        end_char=50,
    )

    response = CitationResponse.model_validate(citation)

    assert response.evidence_id == citation.evidence_id
    assert response.document_id == citation.document_id
    assert response.document_version_id == citation.document_version_id
    assert response.chunk_id == citation.chunk_id
    assert response.chunk_index == citation.chunk_index
    assert response.content == citation.content
    assert response.page_numbers == citation.page_numbers
    assert response.start_char == citation.start_char
    assert response.end_char == citation.end_char


def test_rag_query_response_success() -> None:
    citation = Citation(
        evidence_id="ev_123",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="a",
        page_numbers=(1,),
        start_char=0,
        end_char=44,
    )

    response = RAGQueryResponse(
        answer="KnowFlow utiliza una arquitectura modular.",
        citations=(CitationResponse.model_validate(citation),),
        input_tokens=100,
        output_tokens=50,
        latency_ms=250,
        abstained=False,
    )

    assert response.answer == "KnowFlow utiliza una arquitectura modular."
    assert len(response.citations) == 1
    assert response.input_tokens == 100
    assert response.output_tokens == 50
    assert response.latency_ms == 250
    assert response.abstained is False


def test_rag_query_response_supports_abstention() -> None:
    response = RAGQueryResponse(
        answer="No dispongo de evidencias suficientes para responder.",
        citations=(),
        input_tokens=0,
        output_tokens=0,
        latency_ms=0,
        abstained=True,
    )

    assert response.citations == ()
    assert response.abstained is True


def test_rag_query_response_rejects_negative_token_count() -> None:
    with pytest.raises(ValidationError):
        RAGQueryResponse(
            answer="Respuesta",
            citations=(),
            input_tokens=-1,
            output_tokens=0,
            latency_ms=0,
            abstained=False,
        )


def test_rag_query_response_rejects_negative_latency() -> None:
    with pytest.raises(ValidationError):
        RAGQueryResponse(
            answer="Respuesta",
            citations=(),
            input_tokens=0,
            output_tokens=0,
            latency_ms=-1,
            abstained=False,
        )
