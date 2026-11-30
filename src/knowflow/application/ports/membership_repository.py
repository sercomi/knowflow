from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.membership import Membership


class MembershipRepository(Protocol):
    async def create(self, membership: Membership) -> Membership:
        """Persiste una membresía."""
        ...

    async def get_by_id(
        self,
        membership_id: UUID,
        organization_id: UUID,
    ) -> Membership | None:
        """Obtiene una membresía por su identificador."""
        ...

    async def get_by_user_and_organization(
        self,
        user_id: UUID,
        organization_id: UUID,
    ) -> Membership | None:
        """Obtiene la membresía de un usuario en una organización."""
        ...

    async def list_by_organization(
        self,
        organization_id: UUID,
    ) -> list[Membership]:
        """Lista las membresías de una organización."""
        ...

    async def count_active_owners(
        self,
        organization_id: UUID,
    ) -> int:
        """Cuenta los propietarios activos de una organización."""
        ...

    async def update(
        self,
        membership: Membership,
        organization_id: UUID,
    ) -> Membership:
        """Actualiza una membresía."""
        ...
