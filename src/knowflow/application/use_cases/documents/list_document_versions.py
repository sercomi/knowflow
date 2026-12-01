from uuid import UUID

from knowflow.application.dto.document_dto import DocumentVersionDTO
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.exceptions import EntityNotFoundError


class ListDocumentVersions:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def execute(
        self,
        *,
        document_id: UUID,
        organization_id: UUID,
        requester_id: UUID,
    ) -> list[DocumentVersionDTO]:
        async with self._uow:
            organization = await self._uow.organizations.get_by_id(organization_id)
            if organization is None or not organization.is_active:
                raise EntityNotFoundError("Document not found")

            membership = await self._uow.memberships.get_by_user_and_organization(
                requester_id, organization_id
            )
            if membership is None or not membership.is_active:
                raise EntityNotFoundError("Document not found")

            document = await self._uow.documents.get_by_id(document_id, organization_id)
            if document is None:
                raise EntityNotFoundError("Document not found")

            versions = await self._uow.document_versions.list_by_document(
                document_id, organization_id
            )

            return [
                DocumentVersionDTO(
                    id=version.id,
                    document_id=version.document_id,
                    organization_id=version.organization_id,
                    version_number=version.version_number,
                    original_filename=version.original_filename,
                    content_type=version.content_type,
                    size_bytes=version.size_bytes,
                    checksum_sha256=version.checksum_sha256,
                    created_by=version.created_by,
                    created_at=version.created_at,
                )
                for version in versions
            ]
