from datetime import UTC, datetime
from time import perf_counter

from knowflow.application.dto.answer_evaluation_case import AnswerEvaluationCase
from knowflow.application.dto.answer_evaluation_result import AnswerEvaluationResult
from knowflow.application.dto.operation_metric import OperationMetric
from knowflow.application.evaluation.citation_evaluator import CitationEvaluator
from knowflow.application.ports.answer_judge import AnswerJudge
from knowflow.application.ports.metrics_recorder import MetricsRecorder


class AnswerEvaluator:
    def __init__(
        self,
        answer_judge: AnswerJudge,
        citation_evaluator: CitationEvaluator,
        metrics_recorder: MetricsRecorder,
    ) -> None:
        self._answer_judge = answer_judge
        self._citation_evaluator = citation_evaluator
        self._metrics_recorder = metrics_recorder

    async def evaluate(
        self,
        case: AnswerEvaluationCase,
    ) -> AnswerEvaluationResult:
        started_at = perf_counter()

        try:
            judge_result = await self._answer_judge.evaluate(case)
        except Exception as exc:
            await self._metrics_recorder.record(
                OperationMetric(
                    organization_id=case.organization_id,
                    operation="answer_evaluation",
                    provider=None,
                    model=None,
                    latency_ms=int((perf_counter() - started_at) * 1000),
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost=None,
                    status="error",
                    error_type=type(exc).__name__,
                    created_at=datetime.now(UTC),
                )
            )
            raise

        await self._metrics_recorder.record(
            OperationMetric(
                organization_id=case.organization_id,
                operation="answer_evaluation",
                provider=judge_result.provider,
                model=judge_result.model,
                latency_ms=judge_result.latency_ms,
                input_tokens=judge_result.input_tokens,
                output_tokens=judge_result.output_tokens,
                estimated_cost=None,
                status="success",
                error_type=None,
                created_at=datetime.now(UTC),
            )
        )

        if case.expected_citation_ids is not None:
            citation_accuracy = self._citation_evaluator.evaluate(
                case.rag_response.citations,
                case.expected_citation_ids,
            )
        else:
            if judge_result.citation_accuracy is None:
                raise ValueError(
                    "The answer judge must provide citation_accuracy "
                    "when expected citation IDs are not available"
                )

            citation_accuracy = judge_result.citation_accuracy

        return AnswerEvaluationResult(
            faithfulness=judge_result.faithfulness,
            answer_relevancy=judge_result.answer_relevancy,
            citation_accuracy=citation_accuracy,
        )
