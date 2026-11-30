from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    DuplicateEntityError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@dataclass(frozen=True, slots=True)
class AddMemberCommand:
    organization_id: UUID
    requester_id: UUID
    user_id: UUID
    role: MembershipRole


class AddMember:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(self, command: AddMemberCommand) -> Membership:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id_for_update(
                command.organization_id
            )

            if organization is None:
                raise EntityNotFoundError("Organization not found")

            if not organization.is_active:
                raise BusinessRuleViolationError(
                    "Cannot add members to an inactive organization"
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
                raise PermissionDeniedError("Insufficient permissions to add members")

            if command.role not in {
                MembershipRole.ADMIN,
                MembershipRole.MEMBER,
            }:
                raise BusinessRuleViolationError(
                    "New members can only be assigned ADMIN or MEMBER roles"
                )

            user = await self._uow.users.get_by_id(command.user_id)

            if user is None:
                raise EntityNotFoundError("User not found")

            if not user.is_active:
                raise BusinessRuleViolationError("Cannot add an inactive user")

            existing_membership = (
                await self._uow.memberships.get_by_user_and_organization(
                    command.user_id,
                    command.organization_id,
                )
            )

            if existing_membership is not None:
                raise DuplicateEntityError(
                    "User already has a membership in this organization"
                )

            membership = Membership(
                user_id=command.user_id,
                organization_id=command.organization_id,
                role=command.role,
            )

            await self._uow.memberships.create(membership)
            await self._uow.commit()

            return membership
