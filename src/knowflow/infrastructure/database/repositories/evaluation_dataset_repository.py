from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from knowflow.domain.entities.evaluation_dataset import EvaluationDataset
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersion,
    EvaluationDatasetVersionStatus,
)
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.models import (
    EvaluationDatasetCaseModel,
    EvaluationDatasetExpectedCitationModel,
    EvaluationDatasetModel,
    EvaluationDatasetRelevantChunkModel,
    EvaluationDatasetVersionModel,
)


class SqlAlchemyEvaluationDatasetRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        dataset_id: UUID,
        organization_id: UUID,
    ) -> EvaluationDataset | None:
        statement = (
            select(EvaluationDatasetModel)
            .where(
                EvaluationDatasetModel.id == dataset_id,
                EvaluationDatasetModel.organization_id == organization_id,
            )
            .options(
                selectinload(EvaluationDatasetModel.versions)
                .selectinload(EvaluationDatasetVersionModel.cases)
                .selectinload(EvaluationDatasetCaseModel.relevant_chunks),
                selectinload(EvaluationDatasetModel.versions)
                .selectinload(EvaluationDatasetVersionModel.cases)
                .selectinload(EvaluationDatasetCaseModel.expected_citations),
            )
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    @staticmethod
    def _to_domain(model: EvaluationDatasetModel) -> EvaluationDataset:
        versions = tuple(
            EvaluationDatasetVersion(
                id=version.id,
                dataset_id=version.dataset_id,
                organization_id=version.organization_id,
                version_number=version.version_number,
                status=EvaluationDatasetVersionStatus(version.status),
                created_at=version.created_at,
                published_at=version.published_at,
                cases=tuple(
                    EvaluationDatasetCase(
                        id=case.id,
                        organization_id=case.organization_id,
                        query=case.query,
                        relevant_chunks={
                            chunk.document_chunk_id: chunk.relevance_score
                            for chunk in case.relevant_chunks
                        },
                        expected_citations=frozenset(
                            citation.document_chunk_id
                            for citation in case.expected_citations
                        ),
                        created_at=case.created_at,
                    )
                    for case in sorted(
                        version.cases,
                        key=lambda item: (item.created_at, item.id),
                    )
                ),
            )
            for version in sorted(
                model.versions,
                key=lambda item: item.version_number,
            )
        )

        return EvaluationDataset(
            id=model.id,
            organization_id=model.organization_id,
            name=model.name,
            description=model.description,
            created_at=model.created_at,
            versions=versions,
        )

    async def add(self, dataset: EvaluationDataset) -> None:
        model = EvaluationDatasetModel(
            id=dataset.id,
            organization_id=dataset.organization_id,
            name=dataset.name,
            description=dataset.description,
            created_at=dataset.created_at,
            versions=[
                EvaluationDatasetVersionModel(
                    id=version.id,
                    dataset_id=version.dataset_id,
                    organization_id=version.organization_id,
                    version_number=version.version_number,
                    status=version.status.value,
                    created_at=version.created_at,
                    published_at=version.published_at,
                    cases=[
                        EvaluationDatasetCaseModel(
                            id=case.id,
                            dataset_version_id=version.id,
                            organization_id=case.organization_id,
                            query=case.query,
                            created_at=case.created_at,
                            relevant_chunks=[
                                EvaluationDatasetRelevantChunkModel(
                                    evaluation_case_id=case.id,
                                    document_chunk_id=chunk_id,
                                    organization_id=case.organization_id,
                                    relevance_score=relevance_score,
                                )
                                for chunk_id, relevance_score in (
                                    case.relevant_chunks.items()
                                )
                            ],
                            expected_citations=[
                                EvaluationDatasetExpectedCitationModel(
                                    evaluation_case_id=case.id,
                                    document_chunk_id=chunk_id,
                                    organization_id=case.organization_id,
                                )
                                for chunk_id in case.expected_citations
                            ],
                        )
                        for case in version.cases
                    ],
                )
                for version in dataset.versions
            ],
        )

        self._session.add(model)

    async def update(self, dataset: EvaluationDataset) -> None:
        statement = (
            select(EvaluationDatasetModel)
            .where(
                EvaluationDatasetModel.id == dataset.id,
                EvaluationDatasetModel.organization_id == dataset.organization_id,
            )
            .options(
                selectinload(EvaluationDatasetModel.versions)
                .selectinload(EvaluationDatasetVersionModel.cases)
                .selectinload(EvaluationDatasetCaseModel.relevant_chunks),
                selectinload(EvaluationDatasetModel.versions)
                .selectinload(EvaluationDatasetVersionModel.cases)
                .selectinload(EvaluationDatasetCaseModel.expected_citations),
            )
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        if model is None:
            raise EntityNotFoundError("Evaluation dataset not found")

        existing_domain = self._to_domain(model)
        existing_versions = {
            version.id: version for version in existing_domain.versions
        }
        incoming_versions = {version.id: version for version in dataset.versions}
        for version in dataset.versions:
            if (
                version.dataset_id != dataset.id
                or version.organization_id != dataset.organization_id
            ):
                raise ValueError("Dataset version identity mismatch")

        if not existing_versions.keys() <= incoming_versions.keys():
            raise ValueError("Existing dataset versions cannot be removed")

        for version_id, existing_version in existing_versions.items():
            incoming_version = incoming_versions[version_id]

            if (
                incoming_version.version_number != existing_version.version_number
                or incoming_version.created_at != existing_version.created_at
            ):
                raise ValueError("Dataset version metadata cannot be modified")

            if (
                existing_version.status == EvaluationDatasetVersionStatus.PUBLISHED
                and incoming_version != existing_version
            ):
                raise ValueError("Published versions cannot be modified")

        model.name = dataset.name
        model.description = dataset.description

        existing_models = {version.id: version for version in model.versions}
        updated_models = []

        for version in sorted(
            dataset.versions,
            key=lambda item: item.version_number,
        ):
            version_model = existing_models.get(version.id)

            if version_model is None:
                if version.status != EvaluationDatasetVersionStatus.DRAFT:
                    raise ValueError("New dataset versions must start as draft")

                expected_version_number = (
                    max(
                        existing_version.version_number
                        for existing_version in existing_versions.values()
                    )
                    + 1
                )

                if version.version_number != expected_version_number:
                    raise ValueError("Invalid dataset version number")

                version_model = EvaluationDatasetVersionModel(
                    id=version.id,
                    dataset_id=version.dataset_id,
                    organization_id=version.organization_id,
                    version_number=version.version_number,
                    status=version.status.value,
                    created_at=version.created_at,
                    published_at=version.published_at,
                    cases=[
                        self._to_case_model(case, version.id) for case in version.cases
                    ],
                )
            elif version.status == EvaluationDatasetVersionStatus.PUBLISHED:
                # La versión publicada ya existente no necesita modificaciones.
                if (
                    version_model.status
                    == EvaluationDatasetVersionStatus.PUBLISHED.value
                ):
                    updated_models.append(version_model)
                    continue

                # Transición de draft a published.
                version_model.status = version.status.value
                version_model.published_at = version.published_at
                self._sync_cases(version_model, version.cases)
            else:
                self._sync_cases(version_model, version.cases)

            updated_models.append(version_model)

        model.versions[:] = updated_models

    @staticmethod
    def _to_case_model(
        case: EvaluationDatasetCase,
        dataset_version_id: UUID,
    ) -> EvaluationDatasetCaseModel:
        return EvaluationDatasetCaseModel(
            id=case.id,
            dataset_version_id=dataset_version_id,
            organization_id=case.organization_id,
            query=case.query,
            created_at=case.created_at,
            relevant_chunks=[
                EvaluationDatasetRelevantChunkModel(
                    evaluation_case_id=case.id,
                    document_chunk_id=chunk_id,
                    organization_id=case.organization_id,
                    relevance_score=relevance_score,
                )
                for chunk_id, relevance_score in case.relevant_chunks.items()
            ],
            expected_citations=[
                EvaluationDatasetExpectedCitationModel(
                    evaluation_case_id=case.id,
                    document_chunk_id=chunk_id,
                    organization_id=case.organization_id,
                )
                for chunk_id in case.expected_citations
            ],
        )

    @classmethod
    def _sync_cases(
        cls,
        version_model: EvaluationDatasetVersionModel,
        cases: tuple[EvaluationDatasetCase, ...],
    ) -> None:
        existing_cases = {case.id: case for case in version_model.cases}
        incoming_ids = {case.id for case in cases}

        version_model.cases[:] = [
            case_model
            for case_model in version_model.cases
            if case_model.id in incoming_ids
        ]

        for case in cases:
            case_model = existing_cases.get(case.id)

            if case_model is None:
                version_model.cases.append(cls._to_case_model(case, version_model.id))
                continue

            case_model.query = case.query
            cls._sync_relevant_chunks(case_model, case)
            cls._sync_expected_citations(case_model, case)

    @staticmethod
    def _sync_relevant_chunks(
        case_model: EvaluationDatasetCaseModel,
        case: EvaluationDatasetCase,
    ) -> None:
        existing = {
            chunk.document_chunk_id: chunk for chunk in case_model.relevant_chunks
        }

        incoming_ids = set(case.relevant_chunks)

        case_model.relevant_chunks[:] = [
            chunk
            for chunk in case_model.relevant_chunks
            if chunk.document_chunk_id in incoming_ids
        ]

        for chunk_id, score in case.relevant_chunks.items():
            chunk_model = existing.get(chunk_id)

            if chunk_model is None:
                case_model.relevant_chunks.append(
                    EvaluationDatasetRelevantChunkModel(
                        evaluation_case_id=case.id,
                        document_chunk_id=chunk_id,
                        organization_id=case.organization_id,
                        relevance_score=score,
                    )
                )
            else:
                chunk_model.relevance_score = score

    @staticmethod
    def _sync_expected_citations(
        case_model: EvaluationDatasetCaseModel,
        case: EvaluationDatasetCase,
    ) -> None:
        existing = {
            citation.document_chunk_id: citation
            for citation in case_model.expected_citations
        }

        case_model.expected_citations[:] = [
            citation
            for citation in case_model.expected_citations
            if citation.document_chunk_id in case.expected_citations
        ]

        for chunk_id in case.expected_citations:
            if chunk_id not in existing:
                case_model.expected_citations.append(
                    EvaluationDatasetExpectedCitationModel(
                        evaluation_case_id=case.id,
                        document_chunk_id=chunk_id,
                        organization_id=case.organization_id,
                    )
                )
