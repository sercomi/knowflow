import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.user import User
from knowflow.infrastructure.database.models.refresh_token import (
    RefreshTokenModel,
)
from knowflow.infrastructure.database.models.user import UserModel


def generate_token_hash() -> str:
    return hashlib.sha256(uuid4().bytes).hexdigest()


async def create_user(session: AsyncSession) -> UserModel:
    user = User(
        email=f"{uuid4().hex}@example.com",
        hashed_password="hashed-password",
    )
    model = UserModel(
        id=user.id,
        email=user.email,
        hashed_password=user.hashed_password,
        is_active=True,
        created_at=user.created_at,
    )
    session.add(model)
    await session.flush()
    return model


@pytest.mark.asyncio
async def test_create_refresh_token(session: AsyncSession) -> None:
    user = await create_user(session)

    token = RefreshTokenModel(
        user_id=user.id,
        token_hash=generate_token_hash(),
        expires_at=datetime.now(UTC) + timedelta(days=7),
        created_at=datetime.now(UTC),
    )
    session.add(token)
    await session.commit()

    result = await session.scalar(
        select(RefreshTokenModel).where(RefreshTokenModel.id == token.id)
    )

    assert result is not None
    assert result.user_id == user.id
    assert result.token_hash == token.token_hash
    assert result.revoked_at is None


@pytest.mark.asyncio
async def test_refresh_token_hash_must_be_unique(
    session: AsyncSession,
) -> None:
    user = await create_user(session)
    expires_at = datetime.now(UTC) + timedelta(days=7)

    session.add_all(
        [
            RefreshTokenModel(
                user_id=user.id,
                token_hash="b" * 64,
                expires_at=expires_at,
                created_at=datetime.now(UTC),
            ),
            RefreshTokenModel(
                user_id=user.id,
                token_hash="b" * 64,
                expires_at=expires_at,
                created_at=datetime.now(UTC),
            ),
        ]
    )

    with pytest.raises(IntegrityError):
        await session.commit()

    await session.rollback()


@pytest.mark.asyncio
async def test_refresh_token_requires_existing_user(
    session: AsyncSession,
) -> None:
    token = RefreshTokenModel(
        user_id=uuid4(),
        token_hash="c" * 64,
        expires_at=datetime.now(UTC) + timedelta(days=7),
        created_at=datetime.now(UTC),
    )
    session.add(token)

    with pytest.raises(IntegrityError):
        await session.commit()

    await session.rollback()


@pytest.mark.asyncio
async def test_refresh_token_revocation_is_persisted(
    session: AsyncSession,
) -> None:
    user = await create_user(session)
    now = datetime.now(UTC)

    token = RefreshTokenModel(
        user_id=user.id,
        token_hash=generate_token_hash(),
        expires_at=now + timedelta(days=7),
        created_at=now,
    )
    session.add(token)
    await session.commit()

    token.revoked_at = now
    await session.commit()

    result = await session.scalar(
        select(RefreshTokenModel).where(RefreshTokenModel.id == token.id)
    )

    assert result is not None
    assert result.revoked_at == now
