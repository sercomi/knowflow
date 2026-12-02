from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from knowflow.domain.entities.refresh_token import RefreshToken


@pytest.fixture
def refresh_token() -> RefreshToken:
    return RefreshToken(
        user_id=uuid4(),
        token_hash="a" * 64,
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )


def test_create_refresh_token(refresh_token: RefreshToken) -> None:
    assert refresh_token.id is not None
    assert refresh_token.is_valid()
    assert not refresh_token.is_revoked


@pytest.mark.parametrize(
    "token_hash",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
    ],
)
def test_invalid_token_hash(token_hash: str) -> None:
    with pytest.raises(ValueError, match="hash"):
        RefreshToken(
            user_id=uuid4(),
            token_hash=token_hash,
            expires_at=datetime.now(UTC) + timedelta(days=7),
        )


def test_expired_token_is_invalid() -> None:
    token = RefreshToken(
        user_id=uuid4(),
        token_hash="a" * 64,
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    assert token.is_expired()
    assert not token.is_valid()


def test_revoke_token(refresh_token: RefreshToken) -> None:
    now = datetime.now(UTC)

    refresh_token.revoke(now=now)

    assert refresh_token.is_revoked
    assert not refresh_token.is_valid()
    assert refresh_token.revoked_at == now


def test_revoke_token_twice_preserves_original_date(
    refresh_token: RefreshToken,
) -> None:
    first_revocation = datetime.now(UTC)
    second_revocation = first_revocation + timedelta(minutes=1)

    refresh_token.revoke(now=first_revocation)
    refresh_token.revoke(now=second_revocation)

    assert refresh_token.revoked_at == first_revocation


def test_naive_expiration_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        RefreshToken(
            user_id=uuid4(),
            token_hash="a" * 64,
            expires_at=datetime.now(),
        )


def test_naive_now_is_rejected(refresh_token: RefreshToken) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        refresh_token.is_valid(now=datetime.now())
