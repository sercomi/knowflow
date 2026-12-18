from collections.abc import Sequence

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)


def reciprocal_rank_at_k(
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

    for rank, chunk_id in enumerate(retrieved_chunk_ids[:k], start=1):
        if evaluation_case.relevance_by_chunk_id.get(chunk_id, 0) > 0:
            return 1.0 / rank

    return 0.0
