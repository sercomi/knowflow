from collections.abc import Mapping, Sequence

from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_summary import (
    RetrievalEvaluationSummary,
)
from knowflow.application.evaluation.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
)


class RetrievalEvaluationRunner:
    def __init__(self, evaluator: RetrievalEvaluator) -> None:
        self._evaluator = evaluator

    def evaluate(
        self,
        evaluation_cases: Sequence[RetrievalEvaluationCase],
        retrieved_chunk_ids_by_query: Mapping[str, Sequence[str]],
        k: int,
    ) -> RetrievalEvaluationSummary:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")

        if not evaluation_cases:
            raise ValueError("evaluation_cases cannot be empty")

        query_ids = [case.query_id for case in evaluation_cases]

        if len(query_ids) != len(set(query_ids)):
            raise ValueError("evaluation_cases cannot contain duplicate query IDs")

        expected_query_ids = set(query_ids)
        retrieved_query_ids = set(retrieved_chunk_ids_by_query)

        if expected_query_ids != retrieved_query_ids:
            raise ValueError(
                "retrieved_chunk_ids_by_query must contain exactly "
                "the evaluation query IDs"
            )

        results = [
            self._evaluator.evaluate(
                retrieved_chunk_ids=retrieved_chunk_ids_by_query[case.query_id],
                evaluation_case=case,
                k=k,
            )
            for case in evaluation_cases
        ]

        query_count = len(results)

        return RetrievalEvaluationSummary(
            query_count=query_count,
            k=k,
            mean_recall=sum(result.recall for result in results) / query_count,
            mean_precision=sum(result.precision for result in results) / query_count,
            mean_mrr=sum(result.mrr for result in results) / query_count,
            mean_ndcg=sum(result.ndcg for result in results) / query_count,
        )
