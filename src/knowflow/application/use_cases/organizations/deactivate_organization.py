from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@dataclass(frozen=True, slots=True)
class DeactivateOrganizationCommand:
    organization_id: UUID
    requester_id: UUID


class DeactivateOrganization:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        command: DeactivateOrganizationCommand,
    ) -> Organization:
        async with self._uow as uow:
            organization = await uow.organizations.get_by_id_for_update(
                command.organization_id
            )

            if organization is None:
                raise EntityNotFoundError("Organization not found")

            if not organization.is_active:
                raise BusinessRuleViolationError("Organization is already inactive")

            requester_membership = await uow.memberships.get_by_user_and_organization(
                command.requester_id,
                command.organization_id,
            )

            if requester_membership is None or not requester_membership.is_active:
                raise PermissionDeniedError(
                    "Requester is not an active organization member"
                )

            if requester_membership.role != MembershipRole.OWNER:
                raise PermissionDeniedError("Only OWNER can deactivate an organization")

            organization.is_active = False
            updated_organization = await uow.organizations.update(organization)

            await uow.commit()

            return updated_organization
