from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ProcessDocumentVersionResult:
    document_id: UUID
    document_version_id: UUID
    chunks_created: int

    def __post_init__(self) -> None:
        if self.chunks_created < 0:
            raise ValueError("chunks_created must be greater than or equal to 0")
