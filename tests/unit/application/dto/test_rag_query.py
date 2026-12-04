from uuid import uuid4

import pytest

from knowflow.application.dto.rag_query import RAGQuery


def test_create_rag_query() -> None:
    organization_id = uuid4()
    requester_id = uuid4()

    rag_query = RAGQuery(
        organization_id=organization_id,
        requester_id=requester_id,
        query="What is the company's security policy?",
    )

    assert rag_query.organization_id == organization_id
    assert rag_query.requester_id == requester_id
    assert rag_query.query == "What is the company's security policy?"


@pytest.mark.parametrize("query", ["", " ", "   "])
def test_rag_query_rejects_empty_query(query: str) -> None:
    with pytest.raises(ValueError, match="query must not be empty"):
        RAGQuery(
            organization_id=uuid4(),
            requester_id=uuid4(),
            query=query,
        )


def test_rag_query_is_immutable() -> None:
    rag_query = RAGQuery(
        organization_id=uuid4(),
        requester_id=uuid4(),
        query="What is the company's security policy?",
    )

    with pytest.raises(AttributeError):
        rag_query.query = "Another question"  # type: ignore[misc]
