from uuid import UUID

from knowflow.application.dto.document_dto import DocumentDTO
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.exceptions import EntityNotFoundError


class GetDocument:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        document_id: UUID,
        organization_id: UUID,
        requester_id: UUID,
    ) -> DocumentDTO:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id(organization_id)

            if organization is None or not organization.is_active:
                raise EntityNotFoundError("Document not found")

            membership = await self._uow.memberships.get_by_user_and_organization(
                requester_id,
                organization_id,
            )

            if membership is None or not membership.is_active:
                raise EntityNotFoundError("Document not found")

            document = await self._uow.documents.get_by_id(
                document_id,
                organization_id,
            )

            if document is None:
                raise EntityNotFoundError("Document not found")

            return DocumentDTO(
                id=document.id,
                organization_id=document.organization_id,
                name=document.name,
                description=document.description,
                created_at=document.created_at,
                updated_at=document.updated_at,
            )
