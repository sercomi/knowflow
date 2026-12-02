from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from knowflow.infrastructure.security.jwt_token_service import (
    JwtTokenService,
)


@pytest.fixture
def service() -> JwtTokenService:
    return JwtTokenService(secret_key="a" * 64)


def test_create_and_decode_access_token(
    service: JwtTokenService,
) -> None:
    user_id = uuid4()

    token = service.create_access_token(
        user_id=user_id,
        expires_at=datetime.now(UTC) + timedelta(minutes=15),
    )

    assert service.decode_access_token(token) == user_id


def test_expired_token_is_rejected(
    service: JwtTokenService,
) -> None:
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": datetime.now(UTC) - timedelta(hours=1),
            "exp": datetime.now(UTC) - timedelta(minutes=1),
            "type": "access",
        },
        "a" * 64,
        algorithm="HS256",
    )

    with pytest.raises(ValueError, match="Invalid access token"):
        service.decode_access_token(token)


def test_invalid_signature_is_rejected(
    service: JwtTokenService,
) -> None:
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=15),
            "type": "access",
        },
        "b" * 64,
        algorithm="HS256",
    )

    with pytest.raises(ValueError, match="Invalid access token"):
        service.decode_access_token(token)


def test_refresh_token_type_is_rejected(
    service: JwtTokenService,
) -> None:
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=15),
            "type": "refresh",
        },
        "a" * 64,
        algorithm="HS256",
    )

    with pytest.raises(ValueError, match="Invalid access token"):
        service.decode_access_token(token)


def test_naive_expiration_datetime_is_rejected(
    service: JwtTokenService,
) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        service.create_access_token(
            user_id=uuid4(),
            expires_at=datetime.now() + timedelta(minutes=15),
        )


def test_expiration_in_the_past_is_rejected(
    service: JwtTokenService,
) -> None:
    with pytest.raises(ValueError, match="future"):
        service.create_access_token(
            user_id=uuid4(),
            expires_at=datetime.now(UTC) - timedelta(minutes=1),
        )


def test_short_secret_is_rejected() -> None:
    with pytest.raises(ValueError, match="32 characters"):
        JwtTokenService(secret_key="too-short")


def test_create_refresh_token_returns_random_urlsafe_token() -> None:
    service = JwtTokenService(secret_key="a" * 64)

    first_token = service.create_refresh_token()
    second_token = service.create_refresh_token()

    assert first_token != second_token
    assert len(first_token) > 50
    assert all(character.isalnum() or character in "-_" for character in first_token)
