from uuid import uuid4

import pytest

from knowflow.application.dto.answer_evaluation_case import AnswerEvaluationCase
from knowflow.application.dto.citation import Citation
from knowflow.application.dto.rag_response import RAGResponse

ORGANIZATION_ID = uuid4()


@pytest.fixture
def rag_response() -> RAGResponse:
    citation = Citation(
        evidence_id="evidence-1",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="Relevant evidence content.",
        page_numbers=(1,),
        start_char=0,
        end_char=27,
    )

    return RAGResponse(
        answer="This is an evaluated answer.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=50,
        latency_ms=200,
    )


@pytest.fixture
def valid_case(rag_response: RAGResponse) -> AnswerEvaluationCase:
    return AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
        expected_citation_ids=frozenset({"evidence-1"}),
    )


def test_creates_case_with_expected_citation_ids(
    valid_case: AnswerEvaluationCase,
) -> None:
    assert valid_case.query == "What is the answer?"
    assert valid_case.expected_citation_ids == frozenset({"evidence-1"})


def test_creates_case_without_expected_citation_ids(
    rag_response: RAGResponse,
) -> None:
    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is the answer?",
        rag_response=rag_response,
        contexts=("Relevant evidence content.",),
    )

    assert case.expected_citation_ids is None


@pytest.mark.parametrize("query", ["", " ", "\t"])
def test_rejects_empty_query(
    rag_response: RAGResponse,
    query: str,
) -> None:
    with pytest.raises(ValueError, match="query must not be empty"):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query=query,
            rag_response=rag_response,
            contexts=("Relevant evidence content.",),
        )


def test_rejects_invalid_rag_response() -> None:
    with pytest.raises(TypeError, match="rag_response must be a RAGResponse"):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is the answer?",
            rag_response="invalid",  # type: ignore[arg-type]
            contexts=("Relevant evidence content.",),
        )


@pytest.mark.parametrize(
    "contexts",
    [
        ("",),
        (" ",),
        ("Valid context", ""),
        ("Valid context", "   "),
    ],
)
def test_rejects_empty_context_values(
    rag_response: RAGResponse,
    contexts: tuple[str, ...],
) -> None:
    with pytest.raises(
        ValueError,
        match="contexts must not contain empty values",
    ):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is the answer?",
            rag_response=rag_response,
            contexts=contexts,
        )


def test_rejects_expected_citation_ids_that_are_not_frozenset(
    rag_response: RAGResponse,
) -> None:
    with pytest.raises(
        TypeError,
        match="expected_citation_ids must be a frozenset",
    ):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is the answer?",
            rag_response=rag_response,
            contexts=("Relevant evidence content.",),
            expected_citation_ids={"evidence-1"},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "citation_ids",
    [
        frozenset({""}),
        frozenset({" "}),
        frozenset({"evidence-1", ""}),
    ],
)
def test_rejects_empty_expected_citation_ids(
    rag_response: RAGResponse,
    citation_ids: frozenset[str],
) -> None:
    with pytest.raises(
        ValueError,
        match="expected_citation_ids must not contain empty values",
    ):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is the answer?",
            rag_response=rag_response,
            contexts=("Relevant evidence content.",),
            expected_citation_ids=citation_ids,
        )


def test_rejects_invalid_organization_id(
    rag_response: RAGResponse,
) -> None:
    with pytest.raises(
        TypeError,
        match="organization_id must be a UUID",
    ):
        AnswerEvaluationCase(
            organization_id="invalid",  # type: ignore[arg-type]
            query="What is the answer?",
            rag_response=rag_response,
            contexts=("Relevant evidence content.",),
        )


def test_answer_evaluation_case_accepts_empty_contexts(
    rag_response: RAGResponse,
) -> None:
    case = AnswerEvaluationCase(
        organization_id=ORGANIZATION_ID,
        query="What is KnowFlow?",
        rag_response=rag_response,
        contexts=(),
    )

    assert case.contexts == ()


def test_answer_evaluation_case_rejects_non_tuple_contexts(
    rag_response: RAGResponse,
) -> None:
    with pytest.raises(TypeError, match="contexts must be a tuple"):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is KnowFlow?",
            rag_response=rag_response,
            contexts=["Some context"],  # type: ignore[arg-type]
        )


def test_answer_evaluation_case_rejects_empty_context_values(
    rag_response: RAGResponse,
) -> None:
    with pytest.raises(ValueError, match="contexts must not contain empty values"):
        AnswerEvaluationCase(
            organization_id=ORGANIZATION_ID,
            query="What is KnowFlow?",
            rag_response=rag_response,
            contexts=("Valid context", "  "),
        )
