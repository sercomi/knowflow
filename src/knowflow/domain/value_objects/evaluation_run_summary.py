from dataclasses import dataclass

from knowflow.domain.value_objects.answer_metrics import AnswerMetrics
from knowflow.domain.value_objects.retrieval_metrics import RetrievalMetrics


@dataclass(frozen=True, slots=True)
class EvaluationRunSummary:
    total_cases: int
    successful_cases: int
    failed_cases: int
    retrieval_case_count: int
    answer_case_count: int
    retrieval_metrics: RetrievalMetrics | None = None
    answer_metrics: AnswerMetrics | None = None

    def __post_init__(self) -> None:
        counts = (
            self.total_cases,
            self.successful_cases,
            self.failed_cases,
            self.retrieval_case_count,
            self.answer_case_count,
        )

        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in counts
        ):
            raise ValueError("Summary counts must be non-negative integers")

        if self.retrieval_metrics is not None and not isinstance(
            self.retrieval_metrics, RetrievalMetrics
        ):
            raise ValueError("Invalid retrieval metrics")

        if self.answer_metrics is not None and not isinstance(
            self.answer_metrics, AnswerMetrics
        ):
            raise ValueError("Invalid answer metrics")

        if self.total_cases == 0:
            raise ValueError("Summary must contain at least one case")

        if self.successful_cases + self.failed_cases != self.total_cases:
            raise ValueError("Successful and failed cases must match total cases")

        if self.retrieval_case_count > self.total_cases:
            raise ValueError("Retrieval case count cannot exceed total cases")

        if self.answer_case_count > self.total_cases:
            raise ValueError("Answer case count cannot exceed total cases")

        if self.retrieval_case_count > 0 and self.retrieval_metrics is None:
            raise ValueError("Retrieval metrics are required when cases were evaluated")

        if self.retrieval_case_count == 0 and self.retrieval_metrics is not None:
            raise ValueError("Retrieval metrics require evaluated cases")

        if self.answer_case_count > 0 and self.answer_metrics is None:
            raise ValueError("Answer metrics are required when cases were evaluated")

        if self.answer_case_count == 0 and self.answer_metrics is not None:
            raise ValueError("Answer metrics require evaluated cases")
