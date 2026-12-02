from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.user import User
from knowflow.domain.exceptions import EmailAlreadyRegisteredError
from knowflow.infrastructure.database.models import UserModel


class SqlAlchemyUserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user: User) -> User:
        model = UserModel(
            id=user.id,
            email=user.email,
            hashed_password=user.hashed_password,
            is_active=user.is_active,
            created_at=user.created_at,
        )

        self._session.add(model)

        try:
            await self._session.flush()
        except IntegrityError as exc:
            if self._is_email_conflict(exc):
                raise EmailAlreadyRegisteredError(
                    "Email is already registered"
                ) from exc
            raise

        return self._to_domain(model)

    async def get_by_id(self, user_id: UUID) -> User | None:
        result = await self._session.scalar(
            select(UserModel).where(UserModel.id == user_id)
        )

        if result is None:
            return None

        return self._to_domain(result)

    async def get_by_email(self, email: str) -> User | None:
        normalized_email = email.strip().lower()

        result = await self._session.scalar(
            select(UserModel).where(UserModel.email == normalized_email)
        )

        if result is None:
            return None

        return self._to_domain(result)

    @staticmethod
    def _to_domain(model: UserModel) -> User:
        return User(
            id=model.id,
            email=model.email,
            hashed_password=model.hashed_password,
            is_active=model.is_active,
            created_at=model.created_at,
        )

    @staticmethod
    def _is_email_conflict(exc: IntegrityError) -> bool:
        current: BaseException | None = exc

        while current is not None:
            constraint_name = getattr(current, "constraint_name", None)

            if constraint_name == "uq_users_email":
                return True

            original = getattr(current, "orig", None)
            current = original or current.__cause__ or current.__context__

        return False
