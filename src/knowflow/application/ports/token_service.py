from datetime import datetime
from typing import Protocol
from uuid import UUID


class TokenService(Protocol):
    def create_access_token(
        self,
        *,
        user_id: UUID,
        expires_at: datetime,
    ) -> str: ...

    def decode_access_token(self, token: str) -> UUID: ...

    def create_refresh_token(self) -> str: ...
