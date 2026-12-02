import secrets
from datetime import UTC, datetime
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError

from knowflow.application.ports.token_service import TokenService


class JwtTokenService(TokenService):
    def __init__(
        self,
        *,
        secret_key: str,
        algorithm: str = "HS256",
    ) -> None:
        if len(secret_key) < 32:
            raise ValueError("JWT secret key must contain at least 32 characters")

        self._secret_key = secret_key
        self._algorithm = algorithm

    def create_access_token(
        self,
        *,
        user_id: UUID,
        expires_at: datetime,
    ) -> str:
        if expires_at.tzinfo is None or expires_at.utcoffset() is None:
            raise ValueError("Expiration datetime must be timezone-aware")

        now = datetime.now(UTC)

        if expires_at <= now:
            raise ValueError("Expiration datetime must be in the future")

        payload = {
            "sub": str(user_id),
            "iat": now,
            "exp": expires_at,
            "type": "access",
        }

        return jwt.encode(
            payload,
            self._secret_key,
            algorithm=self._algorithm,
        )

    def decode_access_token(self, token: str) -> UUID:
        try:
            payload = jwt.decode(
                token,
                self._secret_key,
                algorithms=[self._algorithm],
                options={"require": ["sub", "iat", "exp", "type"]},
            )

            if payload.get("type") != "access":
                raise ValueError("Invalid token type")

            return UUID(payload["sub"])

        except (InvalidTokenError, ValueError, TypeError, KeyError) as exc:
            raise ValueError("Invalid access token") from exc

    def create_refresh_token(self) -> str:
        return secrets.token_urlsafe(64)
