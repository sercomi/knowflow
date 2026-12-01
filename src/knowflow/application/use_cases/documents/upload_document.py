import hashlib
import logging
from pathlib import PurePosixPath
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from knowflow.application.dto.document_dto import (
    DocumentDTO,
    DocumentVersionDTO,
    UploadDocumentResult,
)
from knowflow.application.ports.document_storage import DocumentStorage
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.application.validators.document_file_validator import (
    DocumentFileValidator,
)
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.domain.exceptions import DuplicateEntityError, EntityNotFoundError

logger = logging.getLogger(__name__)


class UploadDocument:
    def __init__(
        self,
        *,
        uow: UnitOfWork,
        storage: DocumentStorage,
        validator: DocumentFileValidator,
    ) -> None:
        self._uow = uow
        self._storage = storage
        self._validator = validator

    async def execute(
        self,
        *,
        organization_id: UUID,
        requester_id: UUID,
        filename: str,
        content: bytes,
        description: str | None = None,
    ) -> UploadDocumentResult:
        original_filename = PurePosixPath(filename.replace("\\", "/")).name

        if (
            not original_filename
            or original_filename in {".", ".."}
            or "\x00" in original_filename
            or len(original_filename) > 255
        ):
            raise ValueError("Invalid document filename")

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

            validated_file = self._validator.validate(
                filename=original_filename,
                content=content,
            )

            checksum = hashlib.sha256(content).hexdigest()

            existing_version = await self._uow.document_versions.get_by_checksum(
                organization_id,
                checksum,
            )

            if existing_version is not None:
                existing_document = (
                    await self._uow.documents.get_by_id_including_inactive(
                        existing_version.document_id,
                        organization_id,
                    )
                )

                if existing_document is None:
                    raise EntityNotFoundError("Document not found")

                if not existing_document.is_active:
                    raise DuplicateEntityError(
                        "Document with this content already exists but is inactive"
                    )
                return self._build_result(
                    existing_document,
                    existing_version,
                    created=False,
                )

            storage_key = await self._storage.save(
                content=content,
                content_type=validated_file.content_type,
            )

            try:
                document = Document(
                    organization_id=organization_id,
                    name=original_filename,
                    description=description,
                )

                version = DocumentVersion(
                    document_id=document.id,
                    organization_id=organization_id,
                    version_number=1,
                    storage_key=storage_key,
                    original_filename=original_filename,
                    content_type=validated_file.content_type,
                    size_bytes=len(content),
                    checksum_sha256=checksum,
                    created_by=requester_id,
                )

                await self._uow.documents.create(document)
                await self._uow.document_versions.create(version)
                await self._uow.commit()
            except IntegrityError as exc:
                await self._uow.rollback()

                try:
                    await self._storage.delete(storage_key)
                except Exception:
                    logger.exception(
                        "Failed to clean up document storage after "
                        "persistence failure. storage_key=%s",
                        storage_key,
                    )

                if not self._is_checksum_conflict(exc):
                    raise

                existing_version = await self._uow.document_versions.get_by_checksum(
                    organization_id,
                    checksum,
                )

                if existing_version is None:
                    raise

                existing_document = (
                    await self._uow.documents.get_by_id_including_inactive(
                        existing_version.document_id,
                        organization_id,
                    )
                )

                if existing_document is None:
                    raise EntityNotFoundError("Document not found") from exc

                if not existing_document.is_active:
                    raise DuplicateEntityError(
                        "Document with this content already exists but is inactive"
                    ) from exc

                return self._build_result(
                    existing_document,
                    existing_version,
                    created=False,
                )

            except Exception:
                try:
                    await self._storage.delete(storage_key)
                except Exception:
                    logger.exception(
                        "Failed to clean up document storage after "
                        "persistence failure. storage_key=%s",
                        storage_key,
                    )
                raise

            return self._build_result(
                document,
                version,
                created=True,
            )

    @staticmethod
    def _build_result(
        document: Document,
        version: DocumentVersion,
        *,
        created: bool,
    ) -> UploadDocumentResult:
        return UploadDocumentResult(
            document=DocumentDTO(
                id=document.id,
                organization_id=document.organization_id,
                name=document.name,
                description=document.description,
                created_at=document.created_at,
                updated_at=document.updated_at,
            ),
            version=DocumentVersionDTO(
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
            ),
            created=created,
        )

    @staticmethod
    def _is_checksum_conflict(exc: IntegrityError) -> bool:
        current: BaseException | None = exc.orig
        visited: set[int] = set()

        while current is not None and id(current) not in visited:
            visited.add(id(current))

            diagnostic = getattr(current, "diag", None)
            constraint_name = getattr(
                diagnostic,
                "constraint_name",
                None,
            )

            if constraint_name is None:
                constraint_name = getattr(
                    current,
                    "constraint_name",
                    None,
                )

            if constraint_name == "uq_document_versions_organization_checksum":
                return True

            cause = getattr(current, "__cause__", None)
            context = getattr(current, "__context__", None)
            current = cause or context

        return False
