from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(frozen=True, slots=True)
class DocumentVersion:
    document_id: UUID
    organization_id: UUID
    version_number: int
    storage_key: str
    original_filename: str
    content_type: str
    size_bytes: int
    checksum_sha256: str
    created_by: UUID
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.version_number < 1:
            raise ValueError("Version number must be greater than zero")

        if not self.storage_key.strip():
            raise ValueError("Storage key cannot be empty")

        if not self.original_filename.strip():
            raise ValueError("Original filename cannot be empty")

        if not self.content_type.strip():
            raise ValueError("Content type cannot be empty")

        if self.size_bytes <= 0:
            raise ValueError("File size must be greater than zero")

        checksum = self.checksum_sha256.lower()

        if len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ):
            raise ValueError("Invalid SHA-256 checksum")

        object.__setattr__(self, "checksum_sha256", checksum)
