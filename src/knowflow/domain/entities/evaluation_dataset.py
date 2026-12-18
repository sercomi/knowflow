from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersion,
    EvaluationDatasetVersionStatus,
)
from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    organization_id: UUID
    name: str
    description: str | None = None
    versions: tuple[EvaluationDatasetVersion, ...] = ()
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        name = self.name.strip()

        if not name:
            raise ValueError("Evaluation dataset name cannot be empty")

        if self.description is not None:
            description = self.description.strip()
            object.__setattr__(self, "description", description or None)

        versions = tuple(self.versions)

        version_numbers: set[int] = set()
        version_ids: set[UUID] = set()
        draft_count = 0

        for version in versions:
            if not isinstance(version, EvaluationDatasetVersion):
                raise ValueError(
                    "All versions must be EvaluationDatasetVersion instances"
                )

            if version.organization_id != self.organization_id:
                raise ValueError("All versions must belong to the same organization")

            if version.dataset_id != self.id:
                raise ValueError("All versions must belong to the same dataset")

            if version.version_number in version_numbers:
                raise ValueError("Version numbers must be unique")

            if version.id in version_ids:
                raise ValueError("Version IDs must be unique")

            version_numbers.add(version.version_number)
            version_ids.add(version.id)

            if version.status == EvaluationDatasetVersionStatus.DRAFT:
                draft_count += 1

        if draft_count > 1:
            raise ValueError("Dataset cannot have multiple draft versions")

        if not versions:
            initial_version = EvaluationDatasetVersion(
                dataset_id=self.id,
                organization_id=self.organization_id,
                version_number=1,
            )
            versions = (initial_version,)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "versions", versions)

    @property
    def draft_version(self) -> EvaluationDatasetVersion | None:
        return next(
            (
                version
                for version in self.versions
                if version.status == EvaluationDatasetVersionStatus.DRAFT
            ),
            None,
        )

    @property
    def latest_published_version(self) -> EvaluationDatasetVersion | None:
        published_versions = (
            version
            for version in self.versions
            if version.status == EvaluationDatasetVersionStatus.PUBLISHED
        )

        return max(
            published_versions,
            key=lambda version: version.version_number,
            default=None,
        )

    def add_case(self, case: EvaluationDatasetCase) -> EvaluationDataset:
        draft = self.draft_version

        if draft is None:
            raise ValueError("Dataset has no draft version")

        if case.organization_id != self.organization_id:
            raise ValueError("Case must belong to the same organization")

        if any(existing.id == case.id for existing in draft.cases):
            raise ValueError("Case already exists in draft version")

        updated_version = replace(
            draft,
            cases=(*draft.cases, case),
        )

        return self._replace_version(updated_version)

    def remove_case(self, case_id: UUID) -> EvaluationDataset:
        draft = self.draft_version

        if draft is None:
            raise ValueError("Dataset has no draft version")

        remaining_cases = tuple(case for case in draft.cases if case.id != case_id)

        if len(remaining_cases) == len(draft.cases):
            raise ValueError("Case does not exist in draft version")

        updated_version = replace(
            draft,
            cases=remaining_cases,
        )

        return self._replace_version(updated_version)

    def publish_draft(self) -> EvaluationDataset:
        draft = self.draft_version

        if draft is None:
            raise ValueError("Dataset has no draft version")

        published_version = replace(
            draft,
            status=EvaluationDatasetVersionStatus.PUBLISHED,
            published_at=datetime.now(UTC),
        )

        return self._replace_version(published_version)

    def create_draft(self) -> EvaluationDataset:
        if self.draft_version is not None:
            raise ValueError("Dataset already has a draft version")

        latest = self.latest_published_version

        if latest is None:
            raise ValueError("Dataset has no published version")

        copied_cases = tuple(
            EvaluationDatasetCase(
                organization_id=case.organization_id,
                query=case.query,
                relevant_chunks=case.relevant_chunks,
                expected_citations=case.expected_citations,
                created_at=case.created_at,
            )
            for case in latest.cases
        )

        new_version = EvaluationDatasetVersion(
            dataset_id=self.id,
            organization_id=self.organization_id,
            version_number=latest.version_number + 1,
            cases=copied_cases,
        )

        return replace(
            self,
            versions=(*self.versions, new_version),
        )

    def rename(self, name: str) -> EvaluationDataset:
        return replace(self, name=name)

    def update_description(
        self,
        description: str | None,
    ) -> EvaluationDataset:
        return replace(self, description=description)

    def _replace_version(
        self,
        updated_version: EvaluationDatasetVersion,
    ) -> EvaluationDataset:
        updated_versions = tuple(
            updated_version if version.id == updated_version.id else version
            for version in self.versions
        )

        return replace(self, versions=updated_versions)
