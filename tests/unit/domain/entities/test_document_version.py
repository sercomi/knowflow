from dataclasses import FrozenInstanceError
from datetime import UTC
from uuid import uuid4

import pytest

from knowflow.domain.entities.document_version import DocumentVersion


@pytest.fixture
def document_version() -> DocumentVersion:
    return DocumentVersion(
        document_id=uuid4(),
        organization_id=uuid4(),
        version_number=1,
        storage_key="documents/example.pdf",
        original_filename="example.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256="a" * 64,
        created_by=uuid4(),
    )


def test_create_document_version(document_version: DocumentVersion) -> None:
    assert document_version.version_number == 1
    assert document_version.size_bytes == 1024
    assert document_version.original_filename == "example.pdf"
    assert document_version.content_type == "application/pdf"
    assert len(document_version.checksum_sha256) == 64


def test_document_version_has_organization_id(
    document_version: DocumentVersion,
) -> None:
    assert document_version.organization_id is not None


def test_document_version_normalizes_checksum() -> None:
    version = DocumentVersion(
        document_id=uuid4(),
        organization_id=uuid4(),
        version_number=1,
        storage_key="documents/example.pdf",
        original_filename="example.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256="A" * 64,
        created_by=uuid4(),
    )

    assert version.checksum_sha256 == "a" * 64


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version_number", 0),
        ("storage_key", ""),
        ("original_filename", ""),
        ("content_type", ""),
        ("size_bytes", 0),
        ("checksum_sha256", "invalid"),
    ],
)
def test_invalid_document_version(
    field: str,
    value: object,
) -> None:
    kwargs: dict[str, object] = {
        "document_id": uuid4(),
        "organization_id": uuid4(),
        "version_number": 1,
        "storage_key": "documents/example.pdf",
        "original_filename": "example.pdf",
        "content_type": "application/pdf",
        "size_bytes": 1024,
        "checksum_sha256": "a" * 64,
        "created_by": uuid4(),
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        DocumentVersion(**kwargs)  # type: ignore[arg-type]


def test_document_version_is_immutable(
    document_version: DocumentVersion,
) -> None:
    with pytest.raises(FrozenInstanceError):
        document_version.version_number = 2  # type: ignore[misc]


def test_document_version_has_utc_created_at(
    document_version: DocumentVersion,
) -> None:
    assert document_version.created_at.tzinfo == UTC
