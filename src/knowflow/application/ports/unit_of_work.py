from types import TracebackType
from typing import Protocol, Self

from knowflow.application.ports.membership_repository import MembershipRepository
from knowflow.application.ports.organization_repository import OrganizationRepository
from knowflow.application.ports.user_repository import UserRepository


class UnitOfWork(Protocol):
    users: UserRepository
    organizations: OrganizationRepository
    memberships: MembershipRepository

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...
