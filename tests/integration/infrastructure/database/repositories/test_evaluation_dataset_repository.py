from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.evaluation_dataset import EvaluationDataset
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersionStatus,
)
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyEvaluationDatasetRepository,
)
from tests.integration.infrastructure.database.repositories.helpers import (
    create_evaluation_dataset,
)


@pytest.mark.integration
async def test_add_and_get_by_id(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, chunk_ids = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert result.id == dataset.id
    assert result.organization_id == dataset.organization_id
    assert result.name == dataset.name
    assert result.description == dataset.description

    assert len(result.versions) == 1

    version = result.versions[0]
    assert version.id == dataset.versions[0].id
    assert version.dataset_id == dataset.id
    assert version.version_number == 1
    assert version.status == dataset.versions[0].status

    assert len(version.cases) == 1

    case = version.cases[0]
    assert case.id == dataset.versions[0].cases[0].id
    assert case.query == "How does the system work?"
    assert dict(case.relevant_chunks) == {
        chunk_ids[0]: 3,
        chunk_ids[1]: 2,
    }
    assert case.expected_citations == frozenset({chunk_ids[0]})


@pytest.mark.integration
async def test_get_by_id_returns_none_for_different_organization(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=uuid4(),
    )

    assert result is None


@pytest.mark.integration
async def test_update_modifies_dataset_metadata(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, chunk_ids = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    updated_dataset = dataset.rename("Updated evaluation dataset")
    updated_dataset = updated_dataset.update_description(
        "Updated integration test description"
    )

    await repository.update(updated_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert result.name == "Updated evaluation dataset"
    assert result.description == "Updated integration test description"

    assert len(result.versions) == 1
    assert len(result.versions[0].cases) == 1

    case = result.versions[0].cases[0]
    assert dict(case.relevant_chunks) == {
        chunk_ids[0]: 3,
        chunk_ids[1]: 2,
    }
    assert case.expected_citations == frozenset({chunk_ids[0]})


@pytest.mark.integration
async def test_update_raises_when_dataset_does_not_exist(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    missing_dataset = EvaluationDataset(
        organization_id=dataset.organization_id,
        name="Missing dataset",
    )

    with pytest.raises(EntityNotFoundError):
        await repository.update(missing_dataset)


@pytest.mark.integration
async def test_update_adds_case_to_draft_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, chunk_ids = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    new_case = EvaluationDatasetCase(
        organization_id=dataset.organization_id,
        query="How is document retrieval performed?",
        relevant_chunks={chunk_ids[0]: 3},
        expected_citations=frozenset({chunk_ids[0]}),
    )

    updated_dataset = dataset.add_case(new_case)

    await repository.update(updated_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert len(result.versions) == 1
    assert len(result.versions[0].cases) == 2

    queries = {case.query for case in result.versions[0].cases}
    assert queries == {
        "How does the system work?",
        "How is document retrieval performed?",
    }


@pytest.mark.integration
async def test_update_removes_case_from_draft_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    case_id = dataset.versions[0].cases[0].id
    updated_dataset = dataset.remove_case(case_id)

    await repository.update(updated_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert len(result.versions) == 1
    assert result.versions[0].cases == ()


@pytest.mark.integration
async def test_update_publishes_draft_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()

    await repository.update(published_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert len(result.versions) == 1

    version = result.versions[0]
    assert version.status == published_dataset.versions[0].status
    assert version.published_at is not None
    assert version.published_at == published_dataset.versions[0].published_at


@pytest.mark.integration
async def test_update_creates_new_draft_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()
    await repository.update(published_dataset)
    await session.flush()

    updated_dataset = published_dataset.create_draft()

    await repository.update(updated_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None
    assert len(result.versions) == 2

    versions = {version.version_number: version for version in result.versions}

    assert versions[1].status == published_dataset.versions[0].status
    assert versions[1].published_at is not None

    assert versions[2].status == updated_dataset.versions[1].status
    assert versions[2].published_at is None

    assert len(versions[1].cases) == 1
    assert len(versions[2].cases) == 1

    assert versions[1].cases[0].id != versions[2].cases[0].id


@pytest.mark.integration
async def test_update_rejects_modification_of_published_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()
    await repository.update(published_dataset)
    await session.flush()

    published_version = published_dataset.versions[0]
    published_case = published_version.cases[0]

    modified_case = replace(
        published_case,
        query="Modified query",
    )
    modified_version = replace(
        published_version,
        cases=(modified_case,),
    )
    modified_dataset = replace(
        published_dataset,
        versions=(modified_version,),
    )

    with pytest.raises(
        ValueError,
        match="Published versions cannot be modified",
    ):
        await repository.update(modified_dataset)


@pytest.mark.integration
async def test_update_modifies_case_relevant_chunks_and_expected_citations(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, chunk_ids = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    version = dataset.versions[0]
    case = version.cases[0]

    updated_case = replace(
        case,
        relevant_chunks={chunk_ids[1]: 3},
        expected_citations=frozenset({chunk_ids[1]}),
    )
    updated_version = replace(version, cases=(updated_case,))
    updated_dataset = replace(dataset, versions=(updated_version,))

    await repository.update(updated_dataset)
    await session.flush()

    result = await repository.get_by_id(
        dataset_id=dataset.id,
        organization_id=dataset.organization_id,
    )

    assert result is not None

    updated_case_result = result.versions[0].cases[0]

    assert dict(updated_case_result.relevant_chunks) == {
        chunk_ids[1]: 3,
    }
    assert updated_case_result.expected_citations == frozenset({chunk_ids[1]})


@pytest.mark.integration
async def test_update_rejects_removing_existing_version(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    modified_dataset = replace(dataset, versions=())

    with pytest.raises(
        ValueError,
        match="Existing dataset versions cannot be removed",
    ):
        await repository.update(modified_dataset)


@pytest.mark.integration
async def test_get_by_id_returns_none_when_dataset_does_not_exist(
    session: AsyncSession,
) -> None:
    repository = SqlAlchemyEvaluationDatasetRepository(session)

    result = await repository.get_by_id(
        dataset_id=uuid4(),
        organization_id=uuid4(),
    )

    assert result is None


@pytest.mark.integration
async def test_update_rejects_modifying_draft_version_number(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    modified_version = replace(
        dataset.versions[0],
        version_number=2,
    )
    modified_dataset = replace(
        dataset,
        versions=(modified_version,),
    )

    with pytest.raises(
        ValueError,
        match="Dataset version metadata cannot be modified",
    ):
        await repository.update(modified_dataset)


@pytest.mark.integration
async def test_update_rejects_modifying_draft_version_created_at(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    modified_version = replace(
        dataset.versions[0],
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    modified_dataset = replace(
        dataset,
        versions=(modified_version,),
    )

    with pytest.raises(
        ValueError,
        match="Dataset version metadata cannot be modified",
    ):
        await repository.update(modified_dataset)


@pytest.mark.integration
async def test_update_rejects_adding_published_version_directly(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    new_version = replace(
        dataset.versions[0],
        id=uuid4(),
        version_number=2,
        status=EvaluationDatasetVersionStatus.PUBLISHED,
        published_at=datetime.now(UTC),
    )
    modified_dataset = replace(
        dataset,
        versions=(*dataset.versions, new_version),
    )

    with pytest.raises(
        ValueError,
        match="New dataset versions must start as draft",
    ):
        await repository.update(modified_dataset)


@pytest.mark.integration
async def test_update_rejects_non_sequential_version_number(
    session: AsyncSession,
    session_factory,
    tmp_path,
) -> None:
    dataset, _ = await create_evaluation_dataset(
        session=session,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    repository = SqlAlchemyEvaluationDatasetRepository(session)

    await repository.add(dataset)
    await session.flush()

    published_dataset = dataset.publish_draft()
    await repository.update(published_dataset)
    await session.flush()

    new_version = replace(
        published_dataset.versions[0],
        id=uuid4(),
        version_number=3,
        status=EvaluationDatasetVersionStatus.DRAFT,
        published_at=None,
    )

    modified_dataset = replace(
        published_dataset,
        versions=(*published_dataset.versions, new_version),
    )

    with pytest.raises(
        ValueError,
        match="Invalid dataset version number",
    ):
        await repository.update(modified_dataset)
