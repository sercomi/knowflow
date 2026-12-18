from uuid import UUID

from knowflow.application.dto.answer_evaluation_case import (
    AnswerEvaluationCase,
)
from knowflow.application.dto.evaluation_pipeline_result import (
    EvaluationPipelineResult,
)
from knowflow.application.dto.rag_query import RAGQuery
from knowflow.application.evaluation.answer_evaluator import AnswerEvaluator
from knowflow.application.evaluation.rag_config_mapper import RAGConfigMapper
from knowflow.application.evaluation.retrieval.dto.retrieval_evaluation_case import (
    RetrievalEvaluationCase,
)
from knowflow.application.evaluation.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
)
from knowflow.application.ports.evaluation_pipeline_executor import (
    EvaluationPipelineExecutor,
)
from knowflow.application.services.rag_query_service import RAGQueryService
from knowflow.application.services.retrieval_service import RetrievalService
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.evaluation_run_config import (
    EvaluationRunConfig,
)
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


class DefaultEvaluationPipelineExecutor(EvaluationPipelineExecutor):
    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        rag_query_service: RAGQueryService,
        retrieval_evaluator: RetrievalEvaluator,
        answer_evaluator: AnswerEvaluator,
        rag_config_mapper: RAGConfigMapper,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._rag_query_service = rag_query_service
        self._retrieval_evaluator = retrieval_evaluator
        self._answer_evaluator = answer_evaluator
        self._rag_config_mapper = rag_config_mapper

    async def execute(
        self,
        *,
        organization_id: UUID,
        case: EvaluationDatasetCase,
        mode: EvaluationRunMode,
        config: EvaluationRunConfig,
    ) -> EvaluationPipelineResult:
        rag_config = self._rag_config_mapper.map(config)

        contexts = await self._retrieval_service.retrieve(
            organization_id=organization_id,
            query=case.query,
            limit=rag_config.retrieval_limit,
        )

        retrieval_metrics = None

        if mode in (
            EvaluationRunMode.FULL,
            EvaluationRunMode.RETRIEVAL_ONLY,
        ):
            retrieval_case = RetrievalEvaluationCase(
                query_id=str(case.id),
                relevance_by_chunk_id={
                    str(chunk_id): score
                    for chunk_id, score in case.relevant_chunks.items()
                },
            )

            retrieval_result = self._retrieval_evaluator.evaluate(
                retrieved_chunk_ids=tuple(
                    str(context.chunk_id) for context in contexts
                ),
                evaluation_case=retrieval_case,
                k=rag_config.retrieval_limit,
            )

            retrieval_metrics = RetrievalMetrics(
                recall=retrieval_result.recall,
                precision=retrieval_result.precision,
                mrr=retrieval_result.mrr,
                ndcg=retrieval_result.ndcg,
            )

        answer_metrics = None

        if mode in (
            EvaluationRunMode.FULL,
            EvaluationRunMode.ANSWER_ONLY,
        ):
            rag_response = await self._rag_query_service.execute(
                query=RAGQuery(
                    organization_id=organization_id,
                    query=case.query,
                ),
                config=rag_config,
                contexts=contexts,
            )

            answer_result = await self._answer_evaluator.evaluate(
                AnswerEvaluationCase(
                    organization_id=organization_id,
                    query=case.query,
                    rag_response=rag_response,
                    contexts=rag_response.evaluation_contexts,
                    expected_citation_ids=(
                        frozenset(str(chunk_id) for chunk_id in case.expected_citations)
                        if case.expected_citations
                        else None
                    ),
                )
            )

            answer_metrics = AnswerMetrics(
                faithfulness=answer_result.faithfulness,
                answer_relevancy=answer_result.answer_relevancy,
                citation_accuracy=answer_result.citation_accuracy,
            )

        return EvaluationPipelineResult(
            retrieval_metrics=retrieval_metrics,
            answer_metrics=answer_metrics,
        )
