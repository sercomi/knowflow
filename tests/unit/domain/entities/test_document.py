from uuid import uuid4

import pytest

from knowflow.domain.entities.document import Document


def test_create_document():
    organization_id = uuid4()

    document = Document(
        organization_id=organization_id,
        name="  Contract  ",
        description="  Legal document  ",
    )

    assert document.organization_id == organization_id
    assert document.name == "Contract"
    assert document.description == "Legal document"
    assert document.is_active is True
    assert document.id is not None
    assert document.created_at.tzinfo is not None
    assert document.updated_at.tzinfo is not None


def test_document_without_description():
    document = Document(
        organization_id=uuid4(),
        name="Contract",
    )

    assert document.description is None


def test_document_normalizes_empty_description():
    document = Document(
        organization_id=uuid4(),
        name="Contract",
        description="   ",
    )

    assert document.description is None


def test_document_rejects_empty_name():
    with pytest.raises(ValueError, match="Document name cannot be empty"):
        Document(
            organization_id=uuid4(),
            name="   ",
        )
