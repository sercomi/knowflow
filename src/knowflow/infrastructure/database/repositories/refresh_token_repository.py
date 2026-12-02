from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.refresh_token import RefreshToken
from knowflow.infrastructure.database.models.refresh_token import (
    RefreshTokenModel,
)


class SqlAlchemyRefreshTokenRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, refresh_token: RefreshToken) -> None:
        model = RefreshTokenModel(
            id=refresh_token.id,
            user_id=refresh_token.user_id,
            token_hash=refresh_token.token_hash,
            expires_at=refresh_token.expires_at,
            created_at=refresh_token.created_at,
            revoked_at=refresh_token.revoked_at,
        )
        self._session.add(model)
        await self._session.flush()

    async def get_by_hash(self, token_hash: str) -> RefreshToken | None:
        statement = select(RefreshTokenModel).where(
            RefreshTokenModel.token_hash == token_hash
        )
        model = await self._session.scalar(statement)

        return self._to_entity(model) if model is not None else None

    async def get_by_id(self, token_id: UUID) -> RefreshToken | None:
        model = await self._session.get(RefreshTokenModel, token_id)

        return self._to_entity(model) if model is not None else None

    async def update(self, refresh_token: RefreshToken) -> None:
        statement = (
            update(RefreshTokenModel)
            .where(RefreshTokenModel.id == refresh_token.id)
            .values(
                revoked_at=refresh_token.revoked_at,
                expires_at=refresh_token.expires_at,
            )
            .returning(RefreshTokenModel.id)
        )
        result = await self._session.scalar(statement)

        if result is None:
            raise ValueError("Refresh token not found")

        await self._session.flush()

    async def revoke_all_by_user(self, user_id: UUID) -> int:
        now = datetime.now(UTC)

        statement = (
            update(RefreshTokenModel)
            .where(
                RefreshTokenModel.user_id == user_id,
                RefreshTokenModel.revoked_at.is_(None),
                RefreshTokenModel.expires_at > now,
            )
            .values(revoked_at=now)
            .returning(RefreshTokenModel.id)
        )

        result = await self._session.scalars(statement)
        return len(result.all())

    @staticmethod
    def _to_entity(model: RefreshTokenModel) -> RefreshToken:
        return RefreshToken(
            id=model.id,
            user_id=model.user_id,
            token_hash=model.token_hash,
            expires_at=model.expires_at,
            created_at=model.created_at,
            revoked_at=model.revoked_at,
        )

    async def revoke_if_valid(
        self,
        token_id: UUID,
        *,
        now: datetime,
    ) -> bool:
        statement = (
            update(RefreshTokenModel)
            .where(
                RefreshTokenModel.id == token_id,
                RefreshTokenModel.revoked_at.is_(None),
                RefreshTokenModel.expires_at > now,
            )
            .values(revoked_at=now)
            .returning(RefreshTokenModel.id)
        )

        result = await self._session.scalar(statement)

        return result is not None
