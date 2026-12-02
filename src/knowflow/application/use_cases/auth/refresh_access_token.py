import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from knowflow.application.exceptions.invalid_refresh_token import (
    InvalidRefreshTokenError,
)
from knowflow.application.ports.token_service import TokenService
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.config import settings
from knowflow.domain.entities.refresh_token import RefreshToken


@dataclass(frozen=True, slots=True)
class RefreshAccessTokenResult:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshAccessToken:
    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        token_service: TokenService,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._token_service = token_service

    async def execute(
        self,
        *,
        refresh_token: str,
    ) -> RefreshAccessTokenResult:
        token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()

        async with self._unit_of_work as uow:
            stored_token = await uow.refresh_tokens.get_by_hash(token_hash)

            now = datetime.now(UTC)

            if stored_token is None or not stored_token.is_valid(now=now):
                raise InvalidRefreshTokenError("Invalid refresh token")

            user = await uow.users.get_by_id(stored_token.user_id)

            if user is None or not user.is_active:
                raise InvalidRefreshTokenError("Invalid refresh token")

            consumed = await uow.refresh_tokens.revoke_if_valid(
                stored_token.id,
                now=now,
            )

            if not consumed:
                raise InvalidRefreshTokenError("Invalid refresh token")

            new_refresh_token = self._token_service.create_refresh_token()
            new_refresh_token_hash = hashlib.sha256(
                new_refresh_token.encode("utf-8")
            ).hexdigest()

            new_refresh_token_entity = RefreshToken(
                user_id=user.id,
                token_hash=new_refresh_token_hash,
                expires_at=now + timedelta(days=settings.jwt_refresh_token_expire_days),
            )

            access_token = self._token_service.create_access_token(
                user_id=user.id,
                expires_at=now
                + timedelta(minutes=settings.jwt_access_token_expire_minutes),
            )

            await uow.refresh_tokens.create(new_refresh_token_entity)
            await uow.commit()

            return RefreshAccessTokenResult(
                access_token=access_token,
                refresh_token=new_refresh_token,
            )
