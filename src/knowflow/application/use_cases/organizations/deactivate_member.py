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
class DeactivateMemberCommand:
    organization_id: UUID
    requester_id: UUID
    membership_id: UUID


class DeactivateMember:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        command: DeactivateMemberCommand,
    ) -> Membership:
        async with self._uow as uow:
            organization = await uow.organizations.get_by_id_for_update(
                command.organization_id
            )

            if organization is None:
                raise EntityNotFoundError("Organization not found")

            if not organization.is_active:
                raise BusinessRuleViolationError("Organization is inactive")

            requester_membership = await uow.memberships.get_by_user_and_organization(
                command.requester_id,
                command.organization_id,
            )

            if requester_membership is None or not requester_membership.is_active:
                raise PermissionDeniedError(
                    "Requester is not an active organization member"
                )

            target_membership = await uow.memberships.get_by_id(
                command.membership_id,
                command.organization_id,
            )

            if target_membership is None:
                raise EntityNotFoundError("Membership not found")

            if not target_membership.is_active:
                raise BusinessRuleViolationError("Membership is already inactive")

            is_self_deactivation = requester_membership.id == target_membership.id

            if not is_self_deactivation and requester_membership.role not in (
                MembershipRole.OWNER,
                MembershipRole.ADMIN,
            ):
                raise PermissionDeniedError(
                    "Insufficient permissions to deactivate members"
                )

            if (
                not is_self_deactivation
                and requester_membership.role == MembershipRole.ADMIN
                and target_membership.role == MembershipRole.OWNER
            ):
                raise PermissionDeniedError("ADMIN cannot deactivate an OWNER")

            if target_membership.role == MembershipRole.OWNER:
                active_owners = await uow.memberships.count_active_owners(
                    command.organization_id
                )

                if active_owners <= 1:
                    raise BusinessRuleViolationError(
                        "Cannot deactivate the last active OWNER"
                    )

            target_membership.is_active = False
            updated_membership = await uow.memberships.update(
                target_membership,
                command.organization_id,
            )

            await uow.commit()

            return updated_membership
