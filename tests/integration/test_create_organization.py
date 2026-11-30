from unittest.mock import patch
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.create_organization import (
    CreateOrganization,
    CreateOrganizationCommand,
)
from knowflow.domain.entities.user import User
from knowflow.domain.exceptions import DuplicateEntityError
from knowflow.infrastructure.database.models.organization import (
    OrganizationModel,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


@pytest.mark.integration
async def test_create_organization_rolls_back_if_membership_creation_fails(
    session_factory,
) -> None:
    user = User(
        email=f"rollback-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(user)
        await uow.commit()

    use_case = CreateOrganization(SqlAlchemyUnitOfWork(session_factory))

    command = CreateOrganizationCommand(
        user_id=user.id,
        organization_name="Rollback Organization",
    )

    with (
        patch(
            "knowflow.infrastructure.database.repositories.membership_repository."
            "SqlAlchemyMembershipRepository.create",
            side_effect=DuplicateEntityError("Simulated membership failure"),
        ),
        pytest.raises(DuplicateEntityError),
    ):
        await use_case.execute(command)

    async with session_factory() as session:
        from sqlalchemy import func, select

        result = await session.execute(
            select(func.count())
            .select_from(OrganizationModel)
            .where(OrganizationModel.name == "Rollback Organization")
        )

        assert result.scalar_one() == 0
