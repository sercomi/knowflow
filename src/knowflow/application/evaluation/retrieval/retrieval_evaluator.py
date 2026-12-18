from collections.abc import Sequence

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_result import (
    RetrievalEvaluationResult,
)
from knowflow.application.evaluation.retrieval.metrics.mrr import (
    reciprocal_rank_at_k,
)
from knowflow.application.evaluation.retrieval.metrics.ndcg import ndcg_at_k
from knowflow.application.evaluation.retrieval.metrics.precision import (
    precision_at_k,
)
from knowflow.application.evaluation.retrieval.metrics.recall import recall_at_k


class RetrievalEvaluator:
    def evaluate(
        self,
        retrieved_chunk_ids: Sequence[str],
        evaluation_case: RetrievalEvaluationCase,
        k: int,
    ) -> RetrievalEvaluationResult:
        return RetrievalEvaluationResult(
            query_id=evaluation_case.query_id,
            k=k,
            recall=recall_at_k(
                retrieved_chunk_ids,
                evaluation_case,
                k,
            ),
            precision=precision_at_k(
                retrieved_chunk_ids,
                evaluation_case,
                k,
            ),
            mrr=reciprocal_rank_at_k(
                retrieved_chunk_ids,
                evaluation_case,
                k,
            ),
            ndcg=ndcg_at_k(
                retrieved_chunk_ids,
                evaluation_case,
                k,
            ),
        )
