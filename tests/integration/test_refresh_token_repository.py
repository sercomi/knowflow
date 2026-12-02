import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.refresh_token import RefreshToken
from knowflow.infrastructure.database.models.user import UserModel
from knowflow.infrastructure.database.repositories.refresh_token_repository import (
    SqlAlchemyRefreshTokenRepository,
)
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork


def generate_token_hash() -> str:
    return hashlib.sha256(uuid4().bytes).hexdigest()


async def create_user(session: AsyncSession) -> UserModel:
    user = UserModel(
        id=uuid4(),
        email=f"{uuid4().hex}@example.com",
        hashed_password="hashed-password",
        is_active=True,
        created_at=datetime.now(UTC),
    )
    session.add(user)
    await session.flush()
    return user


def create_refresh_token(
    user_id,
    token_hash: str | None = None,
    *,
    expires_at: datetime | None = None,
    revoked_at: datetime | None = None,
) -> RefreshToken:
    now = datetime.now(UTC)

    return RefreshToken(
        user_id=user_id,
        token_hash=token_hash or generate_token_hash(),
        expires_at=expires_at or now + timedelta(days=7),
        revoked_at=revoked_at,
    )


@pytest.mark.asyncio
async def test_create_and_get_by_hash(session: AsyncSession) -> None:
    user = await create_user(session)
    repository = SqlAlchemyRefreshTokenRepository(session)
    token = create_refresh_token(user.id)

    await repository.create(token)
    await session.commit()

    result = await repository.get_by_hash(token.token_hash)

    assert result is not None
    assert result.id == token.id
    assert result.user_id == user.id
    assert result.token_hash == token.token_hash
    assert result.revoked_at is None


@pytest.mark.asyncio
async def test_get_by_id(session: AsyncSession) -> None:
    user = await create_user(session)
    repository = SqlAlchemyRefreshTokenRepository(session)
    token = create_refresh_token(user.id)

    await repository.create(token)
    await session.commit()

    result = await repository.get_by_id(token.id)

    assert result is not None
    assert result.id == token.id


@pytest.mark.asyncio
async def test_get_by_hash_returns_none_when_not_found(
    session: AsyncSession,
) -> None:
    repository = SqlAlchemyRefreshTokenRepository(session)

    result = await repository.get_by_hash("b" * 64)

    assert result is None


@pytest.mark.asyncio
async def test_update_persists_revocation(session: AsyncSession) -> None:
    user = await create_user(session)
    repository = SqlAlchemyRefreshTokenRepository(session)
    token = create_refresh_token(user.id)

    await repository.create(token)
    await session.commit()

    now = datetime.now(UTC)
    token.revoke(now=now)

    await repository.update(token)
    await session.commit()

    result = await repository.get_by_id(token.id)

    assert result is not None
    assert result.is_revoked
    assert result.revoked_at == now


@pytest.mark.asyncio
async def test_update_nonexistent_token_raises_value_error(
    session: AsyncSession,
) -> None:
    repository = SqlAlchemyRefreshTokenRepository(session)

    token = create_refresh_token(
        uuid4(),
        token_hash="c" * 64,
    )

    with pytest.raises(ValueError, match="not found"):
        await repository.update(token)


@pytest.mark.asyncio
async def test_revoke_all_by_user(session: AsyncSession) -> None:
    user = await create_user(session)
    repository = SqlAlchemyRefreshTokenRepository(session)
    now = datetime.now(UTC)

    tokens = [
        create_refresh_token(user.id),
        create_refresh_token(user.id),
        create_refresh_token(user.id, revoked_at=now),
        create_refresh_token(
            user.id,
            expires_at=now - timedelta(days=1),
        ),
    ]

    for token in tokens:
        await repository.create(token)

    await session.commit()

    revoked_count = await repository.revoke_all_by_user(user.id)
    await session.commit()

    assert revoked_count == 2

    results = [await repository.get_by_id(token.id) for token in tokens]

    assert results[0] is not None and results[0].is_revoked
    assert results[1] is not None and results[1].is_revoked
    assert results[2] is not None and results[2].is_revoked
    assert results[3] is not None and not results[3].is_revoked


@pytest.mark.asyncio
async def test_revoke_all_by_user_does_not_affect_other_users(
    session: AsyncSession,
) -> None:
    user1 = await create_user(session)
    user2 = await create_user(session)

    repository = SqlAlchemyRefreshTokenRepository(session)

    token1 = create_refresh_token(user1.id)
    token2 = create_refresh_token(user2.id)

    await repository.create(token1)
    await repository.create(token2)
    await session.commit()

    revoked_count = await repository.revoke_all_by_user(user1.id)
    await session.commit()

    assert revoked_count == 1

    result1 = await repository.get_by_id(token1.id)
    result2 = await repository.get_by_id(token2.id)

    assert result1 is not None and result1.is_revoked
    assert result2 is not None and not result2.is_revoked


@pytest.mark.asyncio
async def test_revoke_if_valid_returns_true_for_active_token(
    session_factory,
):
    now = datetime.now(UTC)

    async with session_factory() as session:
        user = await create_user(session)
        token = create_refresh_token(user.id)

        await SqlAlchemyRefreshTokenRepository(session).create(token)
        await session.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.refresh_tokens.revoke_if_valid(
            token.id,
            now=now,
        )
        await uow.commit()

    assert result is True


@pytest.mark.asyncio
async def test_revoke_if_valid_returns_false_for_revoked_token(
    session_factory,
):
    now = datetime.now(UTC)

    async with session_factory() as session:
        user = await create_user(session)
        token = create_refresh_token(
            user.id,
            revoked_at=now - timedelta(minutes=1),
        )

        await SqlAlchemyRefreshTokenRepository(session).create(token)
        await session.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.refresh_tokens.revoke_if_valid(
            token.id,
            now=now,
        )

    assert result is False


@pytest.mark.asyncio
async def test_revoke_if_valid_returns_false_for_expired_token(
    session_factory,
):
    now = datetime.now(UTC)

    async with session_factory() as session:
        user = await create_user(session)
        token = create_refresh_token(
            user.id,
            expires_at=now - timedelta(minutes=1),
        )

        await SqlAlchemyRefreshTokenRepository(session).create(token)
        await session.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.refresh_tokens.revoke_if_valid(
            token.id,
            now=now,
        )

    assert result is False


@pytest.mark.asyncio
async def test_revoke_if_valid_returns_false_for_missing_token(
    session_factory,
):
    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.refresh_tokens.revoke_if_valid(
            uuid4(),
            now=datetime.now(UTC),
        )

    assert result is False


@pytest.mark.asyncio
async def test_revoke_if_valid_allows_only_one_concurrent_request(
    session_factory,
):
    async with session_factory() as session:
        user = await create_user(session)
        token = create_refresh_token(user.id)

        await SqlAlchemyRefreshTokenRepository(session).create(token)
        await session.commit()

    async def consume_token() -> bool:
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            result = await uow.refresh_tokens.revoke_if_valid(
                token.id,
                now=datetime.now(UTC),
            )
            await uow.commit()
            return result

    results = await asyncio.gather(
        consume_token(),
        consume_token(),
    )

    assert sorted(results) == [False, True]
