from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(slots=True)
class Organization:
    name: str
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    is_active: bool = True

    def __post_init__(self) -> None:
        self.name = self.name.strip()

        if not self.name:
            raise ValueError("Organization name cannot be empty")
