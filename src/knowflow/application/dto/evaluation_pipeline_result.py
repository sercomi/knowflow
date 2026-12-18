from dataclasses import dataclass

from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@dataclass(frozen=True, slots=True)
class EvaluationPipelineResult:
    retrieval_metrics: RetrievalMetrics | None = None
    answer_metrics: AnswerMetrics | None = None
