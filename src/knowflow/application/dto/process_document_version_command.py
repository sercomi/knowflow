from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ProcessDocumentVersionCommand:
    organization_id: UUID
    document_id: UUID
    document_version_id: UUID
