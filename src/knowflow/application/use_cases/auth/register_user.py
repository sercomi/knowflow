from dataclasses import dataclass
from uuid import UUID

from knowflow.application.ports.password_hasher import PasswordHasher
from knowflow.application.ports.unit_of_work import UnitOfWork
from knowflow.domain.entities.user import User
from knowflow.domain.exceptions import EmailAlreadyRegisteredError


@dataclass(frozen=True, slots=True)
class RegisterUserResult:
    user_id: UUID
    email: str


class RegisterUser:
    MIN_PASSWORD_LENGTH = 12

    def __init__(
        self,
        *,
        unit_of_work: UnitOfWork,
        password_hasher: PasswordHasher,
    ) -> None:
        self._unit_of_work = unit_of_work
        self._password_hasher = password_hasher

    async def execute(
        self,
        *,
        email: str,
        password: str,
    ) -> RegisterUserResult:
        normalized_email = email.strip().lower()

        if not normalized_email:
            raise ValueError("Email is required")

        if len(password) < self.MIN_PASSWORD_LENGTH:
            raise ValueError(
                f"Password must contain at least {self.MIN_PASSWORD_LENGTH} characters"
            )

        async with self._unit_of_work as uow:
            existing_user = await uow.users.get_by_email(normalized_email)

            if existing_user is not None:
                raise EmailAlreadyRegisteredError("Email is already registered")

            user = User(
                email=normalized_email,
                hashed_password=self._password_hasher.hash(password),
            )

            await uow.users.create(user)
            await uow.commit()

            return RegisterUserResult(
                user_id=user.id,
                email=user.email,
            )
