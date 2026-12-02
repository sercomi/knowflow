import hashlib
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from knowflow.application.dto.document_dto import (
    DocumentDTO,
    DocumentVersionDTO,
)
from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import DuplicateEntityError, EntityNotFoundError


@pytest.fixture
def uow() -> AsyncMock:
    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def storage() -> AsyncMock:
    document_storage = AsyncMock()
    document_storage.save.return_value = str(uuid4())
    return document_storage


@pytest.fixture
def validator() -> MagicMock:
    file_validator = MagicMock()
    file_validator.validate.return_value = MagicMock(content_type="text/plain")
    return file_validator


@pytest.fixture
def context(uow: AsyncMock) -> dict:
    organization_id = uuid4()
    requester_id = uuid4()

    organization = Organization(name="Test organization")
    organization.id = organization_id

    membership = Membership(
        user_id=requester_id,
        organization_id=organization_id,
        role=MembershipRole.MEMBER,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.document_versions.get_by_checksum.return_value = None

    return {
        "organization_id": organization_id,
        "requester_id": requester_id,
    }


@pytest.fixture
def use_case(
    uow: AsyncMock,
    storage: AsyncMock,
    validator: MagicMock,
) -> UploadDocument:
    return UploadDocument(
        uow=uow,
        storage=storage,
        validator=validator,
    )


def make_checksum_integrity_error() -> IntegrityError:
    original = MagicMock()
    original.diag.constraint_name = "uq_document_versions_organization_checksum"

    return IntegrityError("INSERT", {}, original)


def make_other_integrity_error() -> IntegrityError:
    original = MagicMock()
    original.diag.constraint_name = "uq_other_constraint"

    return IntegrityError("INSERT", {}, original)


@pytest.mark.asyncio
async def test_upload_document_creates_document_and_version(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    validator: MagicMock,
    context: dict,
) -> None:
    content = b"Document content"

    result = await use_case.execute(
        organization_id=context["organization_id"],
        requester_id=context["requester_id"],
        filename="document.txt",
        content=content,
        description="Test description",
    )

    assert result.created is True
    assert isinstance(result.document, DocumentDTO)
    assert isinstance(result.version, DocumentVersionDTO)
    assert result.document.name == "document.txt"
    assert result.document.description == "Test description"
    assert result.version.original_filename == "document.txt"
    assert result.version.size_bytes == len(content)
    assert result.version.checksum_sha256 == hashlib.sha256(content).hexdigest()

    validator.validate.assert_called_once_with(
        filename="document.txt",
        content=content,
    )
    storage.save.assert_awaited_once_with(
        content=content,
        content_type="text/plain",
    )
    uow.documents.create.assert_awaited_once()
    uow.document_versions.create.assert_awaited_once()
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_upload_duplicate_returns_existing_document(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    content = b"Existing document content"
    checksum = hashlib.sha256(content).hexdigest()

    document = Document(
        organization_id=context["organization_id"],
        name="original.txt",
        description="Original description",
    )

    version = DocumentVersion(
        document_id=document.id,
        organization_id=context["organization_id"],
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="original.txt",
        content_type="text/plain",
        size_bytes=len(content),
        checksum_sha256=checksum,
        created_by=context["requester_id"],
    )

    uow.document_versions.get_by_checksum.return_value = version
    uow.documents.get_by_id_including_inactive.return_value = document

    result = await use_case.execute(
        organization_id=context["organization_id"],
        requester_id=context["requester_id"],
        filename="different-name.txt",
        content=content,
        description="Different description",
    )

    assert result.created is False
    assert result.document.id == document.id
    assert result.document.name == "original.txt"
    assert result.document.description == "Original description"
    assert result.version.id == version.id

    storage.save.assert_not_awaited()
    uow.documents.create.assert_not_awaited()
    uow.document_versions.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_organization_rejects_upload(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    uow.organizations.get_by_id.return_value.is_active = False

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    storage.save.assert_not_awaited()
    uow.documents.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_organization_rejects_upload(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    uow.organizations.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    uow.memberships.get_by_user_and_organization.assert_not_awaited()
    storage.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_membership_rejects_upload(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value = None

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    storage.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_membership_rejects_upload(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value.is_active = False

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    storage.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_file_does_not_save(
    use_case: UploadDocument,
    validator: MagicMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    validator.validate.side_effect = ValueError("Invalid file")

    with pytest.raises(ValueError, match="Invalid file"):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"invalid",
        )

    storage.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_storage_failure_does_not_persist(
    use_case: UploadDocument,
    storage: AsyncMock,
    uow: AsyncMock,
    context: dict,
) -> None:
    storage.save.side_effect = OSError("Storage unavailable")

    with pytest.raises(OSError, match="Storage unavailable"):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    uow.documents.create.assert_not_awaited()
    uow.document_versions.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_target",
    ["document", "version", "commit"],
)
async def test_persistence_failure_deletes_stored_file(
    use_case: UploadDocument,
    storage: AsyncMock,
    uow: AsyncMock,
    context: dict,
    failure_target: str,
) -> None:
    error = RuntimeError(f"{failure_target} persistence failed")

    if failure_target == "document":
        uow.documents.create.side_effect = error
    elif failure_target == "version":
        uow.document_versions.create.side_effect = error
    else:
        uow.commit.side_effect = error

    with pytest.raises(RuntimeError, match="persistence failed"):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    storage.delete.assert_awaited_once_with(storage.save.return_value)


@pytest.mark.asyncio
async def test_storage_cleanup_failure_does_not_hide_original_error(
    use_case: UploadDocument,
    storage: AsyncMock,
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.documents.create.side_effect = RuntimeError("Database failure")
    storage.delete.side_effect = OSError("Cleanup failure")

    with pytest.raises(RuntimeError, match="Database failure"):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"content",
        )

    storage.delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".",
        "..",
        "a" * 256 + ".txt",
        "invalid\x00name.txt",
    ],
)
async def test_invalid_filename(
    use_case: UploadDocument,
    storage: AsyncMock,
    context: dict,
    filename: str,
) -> None:
    with pytest.raises(ValueError, match="Invalid document filename"):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename=filename,
            content=b"content",
        )

    storage.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_upload_duplicate_with_inactive_document_raises_error(
    uow,
    storage,
    validator,
    context,
):
    organization_id = context["organization_id"]
    requester_id = context["requester_id"]

    existing_document = Document(
        organization_id=organization_id,
        name="old-document.txt",
        is_active=False,
    )

    existing_version = DocumentVersion(
        document_id=existing_document.id,
        organization_id=organization_id,
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="old-document.txt",
        content_type="text/plain",
        size_bytes=10,
        checksum_sha256=hashlib.sha256(b"test content").hexdigest(),
        created_by=requester_id,
    )

    uow.document_versions.get_by_checksum.return_value = existing_version
    uow.documents.get_by_id_including_inactive.return_value = existing_document

    use_case = UploadDocument(
        uow=uow,
        storage=storage,
        validator=validator,
    )

    with pytest.raises(DuplicateEntityError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
            filename="new-document.txt",
            content=b"test content",
        )

    uow.documents.get_by_id_including_inactive.assert_awaited_once_with(
        existing_document.id,
        organization_id,
    )
    storage.save.assert_not_awaited()
    uow.documents.create.assert_not_awaited()
    uow.document_versions.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_upload_duplicate_without_document_raises_not_found(
    uow,
    storage,
    validator,
    context,
):
    organization_id = context["organization_id"]
    requester_id = context["requester_id"]

    existing_version = DocumentVersion(
        document_id=uuid4(),
        organization_id=organization_id,
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="old-document.txt",
        content_type="text/plain",
        size_bytes=10,
        checksum_sha256=hashlib.sha256(b"test content").hexdigest(),
        created_by=requester_id,
    )

    uow.document_versions.get_by_checksum.return_value = existing_version
    uow.documents.get_by_id_including_inactive.return_value = None

    use_case = UploadDocument(
        uow=uow,
        storage=storage,
        validator=validator,
    )

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
            filename="new-document.txt",
            content=b"test content",
        )

    storage.save.assert_not_awaited()
    uow.documents.create.assert_not_awaited()
    uow.document_versions.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_duplicate_returns_existing_document(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    content = b"Concurrent document content"
    checksum = hashlib.sha256(content).hexdigest()

    document = Document(
        organization_id=context["organization_id"],
        name="original.txt",
    )

    version = DocumentVersion(
        document_id=document.id,
        organization_id=context["organization_id"],
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="original.txt",
        content_type="text/plain",
        size_bytes=len(content),
        checksum_sha256=checksum,
        created_by=context["requester_id"],
    )

    uow.document_versions.get_by_checksum.side_effect = [
        None,
        version,
    ]
    uow.documents.get_by_id_including_inactive.return_value = document
    uow.commit.side_effect = make_checksum_integrity_error()

    result = await use_case.execute(
        organization_id=context["organization_id"],
        requester_id=context["requester_id"],
        filename="concurrent.txt",
        content=content,
    )

    assert result.created is False
    assert result.document.id == document.id
    assert result.version.id == version.id

    uow.rollback.assert_awaited_once()
    storage.save.assert_awaited_once()
    storage.delete.assert_awaited_once_with(storage.save.return_value)

    assert uow.document_versions.get_by_checksum.await_count == 2


@pytest.mark.asyncio
async def test_other_integrity_error_is_propagated(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    error = make_other_integrity_error()
    uow.commit.side_effect = error

    with pytest.raises(IntegrityError) as exc_info:
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="document.txt",
            content=b"Document content",
        )

    assert exc_info.value is error

    uow.rollback.assert_awaited_once()
    storage.delete.assert_awaited_once_with(storage.save.return_value)

    # Solo se ha consultado el checksum antes de guardar.
    uow.document_versions.get_by_checksum.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_duplicate_with_inactive_document_raises_error(
    use_case: UploadDocument,
    uow: AsyncMock,
    storage: AsyncMock,
    context: dict,
) -> None:
    content = b"Inactive concurrent document"
    checksum = hashlib.sha256(content).hexdigest()

    document = Document(
        organization_id=context["organization_id"],
        name="inactive.txt",
        is_active=False,
    )

    version = DocumentVersion(
        document_id=document.id,
        organization_id=context["organization_id"],
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="inactive.txt",
        content_type="text/plain",
        size_bytes=len(content),
        checksum_sha256=checksum,
        created_by=context["requester_id"],
    )

    uow.document_versions.get_by_checksum.side_effect = [
        None,
        version,
    ]
    uow.documents.get_by_id_including_inactive.return_value = document
    uow.commit.side_effect = make_checksum_integrity_error()

    with pytest.raises(DuplicateEntityError):
        await use_case.execute(
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
            filename="new.txt",
            content=content,
        )

    uow.rollback.assert_awaited_once()
    storage.delete.assert_awaited_once_with(storage.save.return_value)
