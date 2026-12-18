from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)


def test_evaluation_dataset_case_creates_with_valid_data() -> None:
    organization_id = uuid4()
    chunk_id = uuid4()
    citation_id = uuid4()

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="  How does authentication work?  ",
        relevant_chunks={chunk_id: 3},
        expected_citations=frozenset({citation_id}),
    )

    assert case.organization_id == organization_id
    assert case.query == "How does authentication work?"
    assert case.relevant_chunks == {chunk_id: 3}
    assert case.expected_citations == frozenset({citation_id})
    assert case.id is not None


def test_evaluation_dataset_case_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query cannot be empty"):
        EvaluationDatasetCase(
            organization_id=uuid4(),
            query="   ",
        )


@pytest.mark.parametrize("score", [-1, 4])
def test_evaluation_dataset_case_rejects_invalid_relevance_score(
    score: int,
) -> None:
    with pytest.raises(ValueError, match="between 0 and 3"):
        EvaluationDatasetCase(
            organization_id=uuid4(),
            query="Test query",
            relevant_chunks={uuid4(): score},
        )


@pytest.mark.parametrize("score", [True, False])
def test_evaluation_dataset_case_rejects_boolean_relevance_score(
    score: bool,
) -> None:
    with pytest.raises(ValueError, match="between 0 and 3"):
        EvaluationDatasetCase(
            organization_id=uuid4(),
            query="Test query",
            relevant_chunks={uuid4(): score},
        )


def test_evaluation_dataset_case_rejects_non_uuid_relevant_chunk_id() -> None:
    with pytest.raises(ValueError, match="Relevant chunk IDs must be UUIDs"):
        EvaluationDatasetCase(
            organization_id=uuid4(),
            query="Test query",
            relevant_chunks={"invalid-id": 3},  # type: ignore[dict-item]
        )


def test_evaluation_dataset_case_rejects_non_uuid_expected_citation_id() -> None:
    with pytest.raises(ValueError, match="Expected citation IDs must be UUIDs"):
        EvaluationDatasetCase(
            organization_id=uuid4(),
            query="Test query",
            expected_citations={"invalid-id"},  # type: ignore[arg-type]
        )


def test_evaluation_dataset_case_allows_empty_evaluation_labels() -> None:
    case = EvaluationDatasetCase(
        organization_id=uuid4(),
        query="Test query",
    )

    assert case.relevant_chunks == {}
    assert case.expected_citations == set()


def test_evaluation_dataset_case_rejects_relevant_chunks_mutation() -> None:
    chunk_id = uuid4()
    case = EvaluationDatasetCase(
        organization_id=uuid4(),
        query="Test query",
        relevant_chunks={chunk_id: 3},
    )

    with pytest.raises(TypeError):
        case.relevant_chunks[chunk_id] = 2  # type: ignore[index]


def test_evaluation_dataset_case_rejects_expected_citations_mutation() -> None:
    case = EvaluationDatasetCase(
        organization_id=uuid4(),
        query="Test query",
        expected_citations=frozenset({uuid4()}),
    )

    with pytest.raises(AttributeError):
        case.expected_citations.add(uuid4())  # type: ignore[attr-defined]
