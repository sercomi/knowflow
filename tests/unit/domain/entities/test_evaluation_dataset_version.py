from datetime import UTC, datetime
from uuid import uuid4

import pytest

from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.evaluation_dataset_version import (
    EvaluationDatasetVersion,
    EvaluationDatasetVersionStatus,
)


def test_evaluation_dataset_version_creates_with_valid_data() -> None:
    organization_id = uuid4()
    dataset_id = uuid4()
    evaluation_case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does authentication work?",
    )

    version = EvaluationDatasetVersion(
        dataset_id=dataset_id,
        organization_id=organization_id,
        version_number=1,
        cases=(evaluation_case,),
    )

    assert version.dataset_id == dataset_id
    assert version.organization_id == organization_id
    assert version.version_number == 1
    assert version.cases == (evaluation_case,)
    assert version.status == EvaluationDatasetVersionStatus.DRAFT
    assert version.published_at is None
    assert version.id is not None
    assert version.created_at.tzinfo == UTC


@pytest.mark.parametrize("version_number", [0, -1])
def test_evaluation_dataset_version_rejects_invalid_version_number(
    version_number: int,
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=uuid4(),
            version_number=version_number,
        )


def test_evaluation_dataset_version_rejects_draft_with_published_date() -> None:
    with pytest.raises(ValueError, match="Draft version cannot have"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=uuid4(),
            version_number=1,
            published_at=datetime.now(UTC),
        )


def test_evaluation_dataset_version_rejects_published_without_date() -> None:
    with pytest.raises(ValueError, match="requires a published date"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=uuid4(),
            version_number=1,
            status=EvaluationDatasetVersionStatus.PUBLISHED,
        )


def test_evaluation_dataset_version_accepts_published_version() -> None:
    published_at = datetime.now(UTC)

    version = EvaluationDatasetVersion(
        dataset_id=uuid4(),
        organization_id=uuid4(),
        version_number=1,
        status=EvaluationDatasetVersionStatus.PUBLISHED,
        published_at=published_at,
    )

    assert version.status == EvaluationDatasetVersionStatus.PUBLISHED
    assert version.published_at == published_at


def test_evaluation_dataset_version_rejects_cases_from_other_organization() -> None:
    organization_id = uuid4()
    evaluation_case = EvaluationDatasetCase(
        organization_id=uuid4(),
        query="Test query",
    )

    with pytest.raises(ValueError, match="same organization"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=organization_id,
            version_number=1,
            cases=(evaluation_case,),
        )


def test_evaluation_dataset_version_rejects_duplicate_case_ids() -> None:
    organization_id = uuid4()
    case_id = uuid4()

    first_case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="First query",
        id=case_id,
    )
    second_case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="Second query",
        id=case_id,
    )

    with pytest.raises(ValueError, match="IDs must be unique"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=organization_id,
            version_number=1,
            cases=(first_case, second_case),
        )


def test_evaluation_dataset_version_rejects_non_case_objects() -> None:
    with pytest.raises(ValueError, match="EvaluationDatasetCase instances"):
        EvaluationDatasetVersion(
            dataset_id=uuid4(),
            organization_id=uuid4(),
            version_number=1,
            cases=("invalid",),  # type: ignore[arg-type]
        )


def test_evaluation_dataset_version_converts_cases_to_tuple() -> None:
    organization_id = uuid4()
    evaluation_case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="Test query",
    )

    version = EvaluationDatasetVersion(
        dataset_id=uuid4(),
        organization_id=organization_id,
        version_number=1,
        cases=[evaluation_case],  # type: ignore[arg-type]
    )

    assert version.cases == (evaluation_case,)
    assert isinstance(version.cases, tuple)
