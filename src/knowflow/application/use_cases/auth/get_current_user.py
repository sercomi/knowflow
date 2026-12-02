from dataclasses import dataclass
from uuid import UUID

from knowflow.application.exceptions.user_not_found import UserNotFoundError
from knowflow.application.ports.unit_of_work import UnitOfWork


@dataclass(frozen=True, slots=True)
class CurrentUserDTO:
    id: UUID
    email: str


class GetCurrentUser:
    def __init__(self, *, unit_of_work: UnitOfWork) -> None:
        self._unit_of_work = unit_of_work

    async def execute(self, *, user_id: UUID) -> CurrentUserDTO:
        async with self._unit_of_work as uow:
            user = await uow.users.get_by_id(user_id)

            if user is None or not user.is_active:
                raise UserNotFoundError("User not found")

            return CurrentUserDTO(
                id=user.id,
                email=user.email,
            )
