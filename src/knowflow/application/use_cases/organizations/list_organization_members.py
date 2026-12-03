from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.membership import Membership
from knowflow.domain.exceptions import (
    EntityNotFoundError,
    PermissionDeniedError,
)


@dataclass(frozen=True, slots=True)
class ListOrganizationMembersQuery:
    organization_id: UUID
    requester_id: UUID


class ListOrganizationMembers:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        query: ListOrganizationMembersQuery,
    ) -> list[Membership]:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id(
                query.organization_id
            )

            if organization is None:
                raise EntityNotFoundError("Organization not found")

            if not organization.is_active:
                raise PermissionDeniedError("Organization is inactive")

            requester_membership = (
                await self._uow.memberships.get_by_user_and_organization(
                    query.requester_id,
                    query.organization_id,
                )
            )

            if requester_membership is None or not requester_membership.is_active:
                raise PermissionDeniedError("Active organization membership required")

            memberships = await self._uow.memberships.list_by_organization(
                query.organization_id
            )

            return [membership for membership in memberships if membership.is_active]
