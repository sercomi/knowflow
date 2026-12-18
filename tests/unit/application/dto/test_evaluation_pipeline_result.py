from knowflow.application.dto.evaluation_pipeline_result import (
    EvaluationPipelineResult,
)
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


def test_evaluation_pipeline_result_defaults_to_no_metrics() -> None:
    result = EvaluationPipelineResult()

    assert result.retrieval_metrics is None
    assert result.answer_metrics is None


def test_evaluation_pipeline_result_with_retrieval_metrics() -> None:
    metrics = RetrievalMetrics(
        recall=0.8,
        precision=0.6,
        mrr=0.9,
        ndcg=0.85,
    )

    result = EvaluationPipelineResult(retrieval_metrics=metrics)

    assert result.retrieval_metrics is metrics
    assert result.answer_metrics is None


def test_evaluation_pipeline_result_with_answer_metrics() -> None:
    metrics = AnswerMetrics(
        faithfulness=0.9,
        answer_relevancy=0.8,
        citation_accuracy=0.75,
    )

    result = EvaluationPipelineResult(answer_metrics=metrics)

    assert result.answer_metrics is metrics
    assert result.retrieval_metrics is None
