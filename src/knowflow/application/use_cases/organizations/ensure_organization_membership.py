from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.exceptions import EntityNotFoundError


class EnsureOrganizationMembership:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        organization_id: UUID,
        requester_id: UUID,
    ) -> None:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id(
                organization_id,
            )

            if organization is None or not organization.is_active:
                raise EntityNotFoundError("Organization not found")

            membership = await self._uow.memberships.get_by_user_and_organization(
                requester_id,
                organization_id,
            )

            if membership is None or not membership.is_active:
                raise EntityNotFoundError("Organization not found")
