from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID, uuid4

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


async def create_document_version(
    *,
    session_factory,
    tmp_path: Path,
    organization_name: str = "Test Organization",
) -> tuple[UUID, UUID]:
    organization = Organization(name=f"{organization_name}-{uuid4()}")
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

    storage = LocalDocumentStorage(
        base_path=tmp_path / str(uuid4()),
    )

    validator = MagicMock()
    validator.validate.return_value = MagicMock(
        content_type="text/plain",
    )

    use_case = UploadDocument(
        uow=SqlAlchemyUnitOfWork(session_factory),
        storage=storage,
        validator=validator,
    )

    result = await use_case.execute(
        organization_id=organization.id,
        requester_id=user.id,
        filename="document.txt",
        content=b"Document content for integration testing.",
    )

    return organization.id, result.version.id
