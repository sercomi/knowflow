import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(slots=True)
class RefreshToken:
    user_id: UUID
    token_hash: str
    expires_at: datetime
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    revoked_at: datetime | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.token_hash):
            raise ValueError("Invalid refresh token hash")

        for name, value in (
            ("expires_at", self.expires_at),
            ("created_at", self.created_at),
        ):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")

        if self.revoked_at is not None and (
            self.revoked_at.tzinfo is None or self.revoked_at.utcoffset() is None
        ):
            raise ValueError("revoked_at must be timezone-aware")

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    def is_expired(self, *, now: datetime | None = None) -> bool:
        current_time = now or datetime.now(UTC)

        if current_time.tzinfo is None or current_time.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        return self.expires_at <= current_time

    def is_valid(self, *, now: datetime | None = None) -> bool:
        return not self.is_revoked and not self.is_expired(now=now)

    def revoke(self, *, now: datetime | None = None) -> None:
        if self.is_revoked:
            return

        revoked_at = now or datetime.now(UTC)

        if revoked_at.tzinfo is None or revoked_at.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

        self.revoked_at = revoked_at
