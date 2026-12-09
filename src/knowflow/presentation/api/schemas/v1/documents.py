from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    name: str
    description: str | None
    created_at: datetime
    updated_at: datetime


class DocumentVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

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


class UploadDocumentResponse(BaseModel):
    document: DocumentResponse
    version: DocumentVersionResponse
    created: bool


class ProcessDocumentVersionResponse(BaseModel):
    document_id: UUID
    document_version_id: UUID
    chunks_created: int
