from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class DocumentDTO:
    id: UUID
    organization_id: UUID
    name: str
    description: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class DocumentVersionDTO:
    id: UUID
    document_id: UUID
    organization_id: UUID
    version_number: int
    original_filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    created_by: UUID
    created_at: datetime


@dataclass(frozen=True, slots=True)
class UploadDocumentResult:
    document: DocumentDTO
    version: DocumentVersionDTO
    created: bool
