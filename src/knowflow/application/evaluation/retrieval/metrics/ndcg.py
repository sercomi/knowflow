import math
from collections.abc import Sequence

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)


def ndcg_at_k(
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

    relevance_by_chunk_id = evaluation_case.relevance_by_chunk_id

    def discounted_gain(relevance_scores: Sequence[int]) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 1)
            for rank, relevance in enumerate(relevance_scores, start=1)
        )

    retrieved_relevance = [
        relevance_by_chunk_id.get(chunk_id, 0) for chunk_id in retrieved_chunk_ids[:k]
    ]

    ideal_relevance = sorted(
        relevance_by_chunk_id.values(),
        reverse=True,
    )[:k]

    dcg = discounted_gain(retrieved_relevance)
    idcg = discounted_gain(ideal_relevance)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg
