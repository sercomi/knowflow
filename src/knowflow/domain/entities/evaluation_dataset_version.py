from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID

from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.value_objects.identifiers import generate_id


class EvaluationDatasetVersionStatus(StrEnum):
    DRAFT = "draft"
    PUBLISHED = "published"


@dataclass(frozen=True, slots=True)
class EvaluationDatasetVersion:
    dataset_id: UUID
    organization_id: UUID
    version_number: int
    cases: tuple[EvaluationDatasetCase, ...] = ()
    id: UUID = field(default_factory=generate_id)
    status: EvaluationDatasetVersionStatus = EvaluationDatasetVersionStatus.DRAFT
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    published_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.version_number < 1:
            raise ValueError("Version number must be greater than zero")

        if self.status == EvaluationDatasetVersionStatus.DRAFT:
            if self.published_at is not None:
                raise ValueError("Draft version cannot have a published date")

        elif self.status == EvaluationDatasetVersionStatus.PUBLISHED:
            if self.published_at is None:
                raise ValueError("Published version requires a published date")

        else:
            raise ValueError("Invalid evaluation dataset version status")

        if not isinstance(self.cases, tuple):
            object.__setattr__(self, "cases", tuple(self.cases))

        case_ids: set[UUID] = set()

        for case in self.cases:
            if not isinstance(case, EvaluationDatasetCase):
                raise ValueError("All cases must be EvaluationDatasetCase instances")

            if case.organization_id != self.organization_id:
                raise ValueError("All cases must belong to the same organization")

            if case.id in case_ids:
                raise ValueError("Evaluation case IDs must be unique")

            case_ids.add(case.id)
