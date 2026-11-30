from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(slots=True)
class Membership:
    user_id: UUID
    organization_id: UUID
    role: MembershipRole
    id: UUID = field(default_factory=generate_id)
    is_active: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
