import pytest

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)


def test_retrieval_evaluation_case_is_created() -> None:
    case = RetrievalEvaluationCase(
        query_id="query-1",
        relevance_by_chunk_id={
            "chunk-1": 3,
            "chunk-2": 1,
            "chunk-3": 0,
        },
    )

    assert case.query_id == "query-1"
    assert case.relevance_by_chunk_id == {
        "chunk-1": 3,
        "chunk-2": 1,
        "chunk-3": 0,
    }


@pytest.mark.parametrize(
    ("query_id", "relevance"),
    [
        ("", {"chunk-1": 3}),
        ("   ", {"chunk-1": 3}),
        ("query-1", {}),
        ("query-1", {"chunk-1": 0}),
        ("query-1", {"chunk-1": -1}),
        ("query-1", {"chunk-1": 4}),
        ("query-1", {"": 3}),
        ("query-1", {"chunk-1": True}),
        ("query-1", {"chunk-1": 1.5}),
    ],
)
def test_retrieval_evaluation_case_rejects_invalid_data(
    query_id: str,
    relevance: dict[str, int],
) -> None:
    with pytest.raises(ValueError):
        RetrievalEvaluationCase(
            query_id=query_id,
            relevance_by_chunk_id=relevance,
        )


def test_retrieval_evaluation_case_is_immutable() -> None:
    relevance = {"chunk-1": 3}

    case = RetrievalEvaluationCase(
        query_id="query-1",
        relevance_by_chunk_id=relevance,
    )

    relevance["chunk-1"] = 0

    assert case.relevance_by_chunk_id["chunk-1"] == 3

    with pytest.raises(TypeError):
        case.relevance_by_chunk_id["chunk-1"] = 0  # type: ignore[index]
