from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_dataset import EvaluationDataset
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersion,
    EvaluationDatasetVersionStatus,
)


def test_evaluation_dataset_creates_with_initial_draft_version() -> None:
    organization_id = uuid4()

    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="  Authentication Evaluation  ",
    )

    assert dataset.name == "Authentication Evaluation"
    assert dataset.organization_id == organization_id
    assert dataset.description is None
    assert len(dataset.versions) == 1

    draft = dataset.draft_version

    assert draft is not None
    assert draft.version_number == 1
    assert draft.status == EvaluationDatasetVersionStatus.DRAFT
    assert draft.cases == ()


def test_evaluation_dataset_normalizes_description() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
        description="  Dataset description  ",
    )

    assert dataset.description == "Dataset description"


def test_evaluation_dataset_normalizes_empty_description_to_none() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
        description="   ",
    )

    assert dataset.description is None


def test_evaluation_dataset_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="name cannot be empty"):
        EvaluationDataset(
            organization_id=uuid4(),
            name="   ",
        )


def test_evaluation_dataset_rejects_versions_from_other_organizations() -> None:
    organization_id = uuid4()

    version = EvaluationDatasetVersion(
        dataset_id=uuid4(),
        organization_id=uuid4(),
        version_number=1,
    )

    with pytest.raises(ValueError, match="same organization"):
        EvaluationDataset(
            organization_id=organization_id,
            name="Authentication",
            versions=(version,),
        )


def test_evaluation_dataset_rejects_versions_from_other_datasets() -> None:
    dataset_id = uuid4()

    version = EvaluationDatasetVersion(
        dataset_id=uuid4(),
        organization_id=uuid4(),
        version_number=1,
    )

    with pytest.raises(ValueError, match="same dataset"):
        EvaluationDataset(
            id=dataset_id,
            organization_id=version.organization_id,
            name="Authentication",
            versions=(version,),
        )


def test_evaluation_dataset_rejects_duplicate_version_numbers() -> None:
    dataset_id = uuid4()
    organization_id = uuid4()

    first_version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
    )
    second_version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
    )

    with pytest.raises(ValueError, match="Version numbers must be unique"):
        EvaluationDataset(
            id=dataset_id,
            organization_id=organization_id,
            name="Authentication",
            versions=(first_version, second_version),
        )


def test_evaluation_dataset_rejects_multiple_draft_versions() -> None:
    dataset_id = uuid4()
    organization_id = uuid4()

    first_version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
    )
    second_version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=2,
    )

    with pytest.raises(ValueError, match="multiple draft versions"):
        EvaluationDataset(
            id=dataset_id,
            organization_id=organization_id,
            name="Authentication",
            versions=(first_version, second_version),
        )


def test_evaluation_dataset_adds_case_to_draft() -> None:
    organization_id = uuid4()
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    )
    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does authentication work?",
    )

    updated_dataset = dataset.add_case(case)

    assert dataset.draft_version is not None
    assert dataset.draft_version.cases == ()
    assert updated_dataset.draft_version is not None
    assert updated_dataset.draft_version.cases == (case,)


def test_evaluation_dataset_rejects_case_from_other_organization() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
    )
    case = EvaluationDatasetCase(
        organization_id=uuid4(),
        query="Test query",
    )

    with pytest.raises(ValueError, match="same organization"):
        dataset.add_case(case)


def test_evaluation_dataset_rejects_duplicate_case() -> None:
    organization_id = uuid4()
    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="Test query",
    )
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    ).add_case(case)

    with pytest.raises(ValueError, match="already exists"):
        dataset.add_case(case)


def test_evaluation_dataset_removes_case_from_draft() -> None:
    organization_id = uuid4()
    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="Test query",
    )
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    ).add_case(case)

    updated_dataset = dataset.remove_case(case.id)

    assert updated_dataset.draft_version is not None
    assert updated_dataset.draft_version.cases == ()


def test_evaluation_dataset_rejects_removing_unknown_case() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
    )

    with pytest.raises(ValueError, match="does not exist"):
        dataset.remove_case(uuid4())


def test_evaluation_dataset_publishes_draft() -> None:
    organization_id = uuid4()
    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="Test query",
    )
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    ).add_case(case)

    published_dataset = dataset.publish_draft()

    assert dataset.draft_version is not None
    assert published_dataset.draft_version is None

    published = published_dataset.latest_published_version

    assert published is not None
    assert published.status == EvaluationDatasetVersionStatus.PUBLISHED
    assert published.published_at is not None
    assert published.cases == (case,)


def test_evaluation_dataset_rejects_publishing_without_draft() -> None:
    organization_id = uuid4()
    version = EvaluationDatasetVersion(
        dataset_id=uuid4(),
        organization_id=organization_id,
        version_number=1,
        status=EvaluationDatasetVersionStatus.PUBLISHED,
        published_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
    )
    dataset = EvaluationDataset(
        id=version.dataset_id,
        organization_id=organization_id,
        name="Authentication",
        versions=(version,),
    )

    with pytest.raises(ValueError, match="no draft version"):
        dataset.publish_draft()


def test_evaluation_dataset_creates_new_draft_from_latest_published() -> None:
    organization_id = uuid4()
    original_case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does authentication work?",
    )
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    ).add_case(original_case)

    published_dataset = dataset.publish_draft()
    updated_dataset = published_dataset.create_draft()

    assert len(updated_dataset.versions) == 2

    new_draft = updated_dataset.draft_version

    assert new_draft is not None
    assert new_draft.version_number == 2
    assert len(new_draft.cases) == 1

    copied_case = new_draft.cases[0]

    assert copied_case.id != original_case.id
    assert copied_case.query == original_case.query
    assert copied_case.relevant_chunks == original_case.relevant_chunks
    assert copied_case.expected_citations == original_case.expected_citations


def test_evaluation_dataset_rejects_creating_draft_when_one_exists() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
    )

    with pytest.raises(ValueError, match="already has a draft"):
        dataset.create_draft()


def test_evaluation_dataset_renames_without_mutating_original() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
    )

    renamed_dataset = dataset.rename("Authorization")

    assert dataset.name == "Authentication"
    assert renamed_dataset.name == "Authorization"


def test_evaluation_dataset_updates_description_without_mutating_original() -> None:
    dataset = EvaluationDataset(
        organization_id=uuid4(),
        name="Authentication",
        description="Original description",
    )

    updated_dataset = dataset.update_description("Updated description")

    assert dataset.description == "Original description"
    assert updated_dataset.description == "Updated description"


def test_evaluation_dataset_published_versions_are_immutable() -> None:
    organization_id = uuid4()
    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Authentication",
    ).publish_draft()

    published = dataset.latest_published_version

    assert published is not None

    with pytest.raises(FrozenInstanceError):
        published.version_number = 2  # type: ignore[misc]
