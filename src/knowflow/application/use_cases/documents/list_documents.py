from uuid import UUID

from knowflow.application.dto.document_dto import DocumentDTO
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.exceptions import EntityNotFoundError


class ListDocuments:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        organization_id: UUID,
        requester_id: UUID,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DocumentDTO]:
        if offset < 0:
            raise ValueError("Offset cannot be negative")

        if not 1 <= limit <= 100:
            raise ValueError("Limit must be between 1 and 100")

        async with self._uow:
            organization = await self._uow.organizations.get_by_id(organization_id)

            if organization is None or not organization.is_active:
                raise EntityNotFoundError("Organization not found")

            membership = await self._uow.memberships.get_by_user_and_organization(
                requester_id,
                organization_id,
            )

            if membership is None or not membership.is_active:
                raise EntityNotFoundError("Organization not found")

            documents = await self._uow.documents.list_by_organization(
                organization_id,
                offset=offset,
                limit=limit,
            )

            return [
                DocumentDTO(
                    id=document.id,
                    organization_id=document.organization_id,
                    name=document.name,
                    description=document.description,
                    created_at=document.created_at,
                    updated_at=document.updated_at,
                )
                for document in documents
            ]
