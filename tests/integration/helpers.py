from uuid import UUID

from knowflow.application.use_cases.organizations.create_organization import (
    CreateOrganization,
    CreateOrganizationCommand,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_organization(
    *,
    session_factory,
    user_id: UUID,
    name: str = "Test Organization",
) -> UUID:
    use_case = CreateOrganization(
        SqlAlchemyUnitOfWork(session_factory),
    )

    organization = await use_case.execute(
        CreateOrganizationCommand(
            user_id=user_id,
            organization_name=name,
        ),
    )

    return organization.id
