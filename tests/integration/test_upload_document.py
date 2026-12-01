import asyncio
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)


class ConcurrentStorage:
    def __init__(self, storage: LocalDocumentStorage) -> None:
        self._storage = storage
        self._barrier = asyncio.Event()
        self._save_count = 0
        self.saved_keys: list[str] = []

    async def save(self, *, content: bytes, content_type: str) -> str:
        self._save_count += 1

        if self._save_count == 2:
            self._barrier.set()

        await self._barrier.wait()

        storage_key = await self._storage.save(
            content=content,
            content_type=content_type,
        )

        self.saved_keys.append(storage_key)
        return storage_key

    async def open(self, storage_key: str) -> bytes:
        return await self._storage.open(storage_key)

    async def delete(self, storage_key: str) -> None:
        await self._storage.delete(storage_key)

    async def exists(self, storage_key: str) -> bool:
        return await self._storage.exists(storage_key)


@pytest.mark.integration
async def test_concurrent_upload_same_document_creates_only_one(
    session_factory,
    tmp_path: Path,
) -> None:
    organization = Organization(name=f"Organization-{uuid4()}")

    user = User(
        email=f"user-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    membership = Membership(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.users.create(user)
        await uow.memberships.create(membership)
        await uow.commit()

    local_storage = LocalDocumentStorage(
        base_path=tmp_path / "documents",
    )

    storage = ConcurrentStorage(local_storage)

    validator = MagicMock()
    validator.validate.return_value = MagicMock(
        content_type="text/plain",
    )

    def create_use_case() -> UploadDocument:
        return UploadDocument(
            uow=SqlAlchemyUnitOfWork(session_factory),
            storage=storage,
            validator=validator,
        )

    content = b"Same document uploaded concurrently"

    first_use_case = create_use_case()
    second_use_case = create_use_case()

    first_result, second_result = await asyncio.gather(
        first_use_case.execute(
            organization_id=organization.id,
            requester_id=user.id,
            filename="document.txt",
            content=content,
        ),
        second_use_case.execute(
            organization_id=organization.id,
            requester_id=user.id,
            filename="document.txt",
            content=content,
        ),
    )

    # Exactly one request must create the document.
    assert sorted([first_result.created, second_result.created]) == [False, True]

    # Both requests must return the same document and version.
    assert first_result.document.id == second_result.document.id
    assert first_result.version.id == second_result.version.id

    # Only one document must exist.
    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        documents = await uow.documents.list_by_organization(
            organization.id,
            offset=0,
            limit=10,
        )

        version = await uow.document_versions.get_by_checksum(
            organization.id,
            first_result.version.checksum_sha256,
        )

    assert len(documents) == 1
    assert documents[0].id == first_result.document.id

    assert version is not None
    assert version.id == first_result.version.id

    # Two files were initially stored, but only one must remain.
    assert len(storage.saved_keys) == 2

    existing_keys = [key for key in storage.saved_keys if await storage.exists(key)]

    assert len(existing_keys) == 1
    assert existing_keys[0] == version.storage_key
