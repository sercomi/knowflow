from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(slots=True)
class Document:
    organization_id: UUID
    name: str
    id: UUID = field(default_factory=generate_id)
    description: str | None = None
    is_active: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        self.name = self.name.strip()

        if not self.name:
            raise ValueError("Document name cannot be empty")

        if self.description is not None:
            self.description = self.description.strip() or None
