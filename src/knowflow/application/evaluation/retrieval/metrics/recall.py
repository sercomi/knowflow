from collections.abc import Sequence

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    evaluation_case: RetrievalEvaluationCase,
    k: int,
) -> float:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    if len(retrieved_chunk_ids) != len(set(retrieved_chunk_ids)):
        raise ValueError("retrieved_chunk_ids cannot contain duplicates")

    if any(not chunk_id.strip() for chunk_id in retrieved_chunk_ids):
        raise ValueError("retrieved chunk IDs cannot be empty")

    relevant_chunk_ids = {
        chunk_id
        for chunk_id, score in evaluation_case.relevance_by_chunk_id.items()
        if score > 0
    }

    retrieved_relevant = relevant_chunk_ids.intersection(retrieved_chunk_ids[:k])

    return len(retrieved_relevant) / len(relevant_chunk_ids)
