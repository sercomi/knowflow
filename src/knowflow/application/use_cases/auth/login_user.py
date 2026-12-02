import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from knowflow.application.exceptions.invalid_credentials import (
    InvalidCredentialsError,
)
from knowflow.application.ports.password_hasher import PasswordHasher
from knowflow.application.ports.token_service import TokenService
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.config import settings
from knowflow.domain.entities.refresh_token import RefreshToken


@dataclass(frozen=True, slots=True)
class LoginUserResult:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class LoginUser:
    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        password_hasher: PasswordHasher,
        token_service: TokenService,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._password_hasher = password_hasher
        self._token_service = token_service

    async def execute(
        self,
        *,
        email: str,
        password: str,
    ) -> LoginUserResult:
        normalized_email = email.strip().lower()

        async with self._unit_of_work as uow:
            user = await uow.users.get_by_email(normalized_email)

            if user is None or not user.is_active:
                raise InvalidCredentialsError("Invalid credentials")

            if not self._password_hasher.verify(
                password,
                user.hashed_password,
            ):
                raise InvalidCredentialsError("Invalid credentials")

            now = datetime.now(UTC)
            access_expires_at = now + timedelta(
                minutes=settings.jwt_access_token_expire_minutes
            )
            refresh_expires_at = now + timedelta(
                days=settings.jwt_refresh_token_expire_days
            )

            access_token = self._token_service.create_access_token(
                user_id=user.id,
                expires_at=access_expires_at,
            )
            refresh_token = self._token_service.create_refresh_token()

            token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()

            refresh_token_entity = RefreshToken(
                user_id=user.id,
                token_hash=token_hash,
                expires_at=refresh_expires_at,
            )

            await uow.refresh_tokens.create(refresh_token_entity)
            await uow.commit()

            return LoginUserResult(
                access_token=access_token,
                refresh_token=refresh_token,
            )
