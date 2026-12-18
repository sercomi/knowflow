from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from knowflow.domain.enums.evaluation_comparison_status import (
    EvaluationComparisonStatus,
)
from knowflow.domain.enums.evaluation_run_case_status import (
    EvaluationRunCaseStatus,
)
from knowflow.domain.enums.evaluation_run_mode import EvaluationRunMode
from knowflow.domain.enums.evaluation_run_status import EvaluationRunStatus
from knowflow.domain.enums.metric_comparison_status import (
    MetricComparisonStatus,
)


class EvaluationRetrievalConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(gt=0)


class EvaluationGenerationConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    model_context_window: int = Field(gt=0)
    max_context_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2, allow_inf_nan=False)


class EvaluationRunConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieval: EvaluationRetrievalConfigRequest
    generation: EvaluationGenerationConfigRequest


class CreateEvaluationRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: UUID
    mode: EvaluationRunMode
    config: EvaluationRunConfigRequest


class EvaluationComparisonThresholdsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recall: float = Field(default=0.02, ge=0, allow_inf_nan=False)
    precision: float = Field(default=0.02, ge=0, allow_inf_nan=False)
    mrr: float = Field(default=0.02, ge=0, allow_inf_nan=False)
    ndcg: float = Field(default=0.02, ge=0, allow_inf_nan=False)
    faithfulness: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    answer_relevancy: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    citation_accuracy: float = Field(default=0.02, ge=0, allow_inf_nan=False)


class CreateEvaluationComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_run_id: UUID
    candidate_run_id: UUID
    thresholds: EvaluationComparisonThresholdsRequest = Field(
        default_factory=EvaluationComparisonThresholdsRequest,
    )


class RetrievalMetricsResponse(BaseModel):
    recall: float
    precision: float
    mrr: float
    ndcg: float


class AnswerMetricsResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    citation_accuracy: float


class EvaluationRunCaseResultResponse(BaseModel):
    id: UUID
    evaluation_case_id: UUID
    status: EvaluationRunCaseStatus
    retrieval_metrics: RetrievalMetricsResponse | None
    answer_metrics: AnswerMetricsResponse | None
    error_type: str | None


class EvaluationRunSummaryResponse(BaseModel):
    total_cases: int
    successful_cases: int
    failed_cases: int
    retrieval_case_count: int
    answer_case_count: int
    retrieval_metrics: RetrievalMetricsResponse | None
    answer_metrics: AnswerMetricsResponse | None


class EvaluationRunResponse(BaseModel):
    id: UUID
    organization_id: UUID
    dataset_id: UUID
    dataset_version_id: UUID
    mode: EvaluationRunMode
    status: EvaluationRunStatus
    config: dict[str, object]
    results: list[EvaluationRunCaseResultResponse]
    summary: EvaluationRunSummaryResponse | None
    created_at: datetime
    completed_at: datetime | None


class MetricComparisonResponse(BaseModel):
    baseline: float | None
    candidate: float | None
    difference: float | None
    threshold: float
    status: MetricComparisonStatus


class EvaluationComparisonSummaryResponse(BaseModel):
    total_metrics: int
    comparable_metrics: int
    not_comparable_metrics: int
    regressions: int
    improvements: int
    unchanged: int
    status: EvaluationComparisonStatus


class EvaluationComparisonResponse(BaseModel):
    id: UUID
    organization_id: UUID
    baseline_run_id: UUID
    candidate_run_id: UUID
    thresholds: EvaluationComparisonThresholdsRequest
    metrics: dict[str, MetricComparisonResponse]
    summary: EvaluationComparisonSummaryResponse
    created_at: datetime
