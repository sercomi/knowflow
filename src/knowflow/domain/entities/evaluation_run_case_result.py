from dataclasses import dataclass, field
from uuid import UUID

from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.identifiers import generate_id
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@dataclass(frozen=True, slots=True)
class EvaluationRunCaseResult:
    evaluation_case_id: UUID
    status: EvaluationRunCaseStatus
    retrieval_metrics: RetrievalMetrics | None = None
    answer_metrics: AnswerMetrics | None = None
    error_type: str | None = None
    id: UUID = field(default_factory=generate_id)

    def __post_init__(self) -> None:
        if not isinstance(self.status, EvaluationRunCaseStatus):
            raise ValueError("Invalid evaluation case status")

        if self.retrieval_metrics is not None and not isinstance(
            self.retrieval_metrics, RetrievalMetrics
        ):
            raise ValueError("Invalid retrieval metrics")

        if self.answer_metrics is not None and not isinstance(
            self.answer_metrics, AnswerMetrics
        ):
            raise ValueError("Invalid answer metrics")

        if self.status == EvaluationRunCaseStatus.SUCCESS:
            if self.error_type is not None:
                raise ValueError("Successful case cannot have an error type")

            if self.retrieval_metrics is None and self.answer_metrics is None:
                raise ValueError("Successful case must contain evaluation metrics")

        elif self.status == EvaluationRunCaseStatus.ERROR:
            if not isinstance(self.error_type, str) or not self.error_type.strip():
                raise ValueError("Failed case requires an error type")

        else:
            raise ValueError("Invalid evaluation case status")

        if self.error_type is not None:
            object.__setattr__(self, "error_type", self.error_type.strip())
