from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(slots=True)
class User:
    email: str
    hashed_password: str
    id: UUID = field(default_factory=generate_id)
    is_active: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        self.email = self.email.strip().lower()

        if not self.email:
            raise ValueError("Email cannot be empty")

        if not self.hashed_password:
            raise ValueError("Hashed password cannot be empty")
