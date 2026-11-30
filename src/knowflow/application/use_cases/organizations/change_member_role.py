from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@dataclass(frozen=True, slots=True)
class ChangeMemberRoleCommand:
    organization_id: UUID
    requester_id: UUID
    membership_id: UUID
    new_role: MembershipRole


class ChangeMemberRole:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        command: ChangeMemberRoleCommand,
    ) -> Membership:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id_for_update(
                command.organization_id
            )

            if organization is None:
                raise EntityNotFoundError("Organization not found")

            if not organization.is_active:
                raise BusinessRuleViolationError(
                    "Cannot modify members of an inactive organization"
                )

            requester_membership = (
                await self._uow.memberships.get_by_user_and_organization(
                    command.requester_id,
                    command.organization_id,
                )
            )

            if requester_membership is None or not requester_membership.is_active:
                raise PermissionDeniedError(
                    "Requester is not an active organization member"
                )

            if requester_membership.role not in {
                MembershipRole.OWNER,
                MembershipRole.ADMIN,
            }:
                raise PermissionDeniedError(
                    "Insufficient permissions to change member roles"
                )

            target_membership = await self._uow.memberships.get_by_id(
                command.membership_id,
                command.organization_id,
            )

            if target_membership is None:
                raise EntityNotFoundError("Membership not found")

            if not target_membership.is_active:
                raise BusinessRuleViolationError("Cannot modify an inactive membership")

            if requester_membership.role == MembershipRole.ADMIN and (
                target_membership.role == MembershipRole.OWNER
                or command.new_role == MembershipRole.OWNER
            ):
                raise PermissionDeniedError(
                    "Admins cannot modify owners or assign the OWNER role"
                )

            if (
                target_membership.role == MembershipRole.OWNER
                and command.new_role != MembershipRole.OWNER
            ):
                active_owners = await self._uow.memberships.count_active_owners(
                    command.organization_id
                )

                if active_owners <= 1:
                    raise BusinessRuleViolationError(
                        "Cannot change the role of the last active owner"
                    )

            target_membership.role = command.new_role

            updated_membership = await self._uow.memberships.update(
                target_membership,
                command.organization_id,
            )

            await self._uow.commit()

            return updated_membership
