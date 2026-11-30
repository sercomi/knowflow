from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


@dataclass(frozen=True, slots=True)
class CreateOrganizationCommand:
    user_id: UUID
    organization_name: str


class CreateOrganization:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        command: CreateOrganizationCommand,
    ) -> Organization:
        async with self._uow:
            user = await self._uow.users.get_by_id(command.user_id)

            if user is None:
                raise EntityNotFoundError("User not found")

            if not user.is_active:
                raise ValueError("Inactive users cannot create organizations")

            organization = Organization(name=command.organization_name)

            await self._uow.organizations.create(organization)

            membership = Membership(
                user_id=user.id,
                organization_id=organization.id,
                role=MembershipRole.OWNER,
            )

            await self._uow.memberships.create(membership)

            await self._uow.commit()

            return organization
