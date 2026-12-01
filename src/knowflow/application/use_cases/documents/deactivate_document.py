from datetime import UTC, datetime
from uuid import UUID

from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


class DeactivateDocument:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        document_id: UUID,
        organization_id: UUID,
        requester_id: UUID,
    ) -> None:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id(organization_id)
            if organization is None or not organization.is_active:
                raise EntityNotFoundError("Document not found")

            membership = await self._uow.memberships.get_by_user_and_organization(
                requester_id,
                organization_id,
            )
            if (
                membership is None
                or not membership.is_active
                or membership.role not in (MembershipRole.OWNER, MembershipRole.ADMIN)
            ):
                raise EntityNotFoundError("Document not found")

            document = await self._uow.documents.get_by_id(
                document_id,
                organization_id,
            )
            if document is None:
                raise EntityNotFoundError("Document not found")

            document.is_active = False
            document.updated_at = datetime.now(UTC)

            await self._uow.documents.update(
                document,
                organization_id,
            )
            await self._uow.commit()
