from datetime import datetime
from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.refresh_token import RefreshToken


class RefreshTokenRepository(Protocol):
    async def create(self, refresh_token: RefreshToken) -> None: ...

    async def get_by_hash(self, token_hash: str) -> RefreshToken | None: ...

    async def get_by_id(self, token_id: UUID) -> RefreshToken | None: ...

    async def update(self, refresh_token: RefreshToken) -> None: ...

    async def revoke_all_by_user(self, user_id: UUID) -> int: ...

    async def revoke_if_valid(
        self,
        token_id: UUID,
        *,
        now: datetime,
    ) -> bool: ...
