from typing import Protocol
from uuid import UUID

from knowflow.domain.entities.organization import Organization


class OrganizationRepository(Protocol):
    async def create(self, organization: Organization) -> Organization:
        """Persiste una organización."""
        ...

    async def get_by_id(self, organization_id: UUID) -> Organization | None:
        """Obtiene una organización por su identificador."""
        ...

    async def get_by_id_for_update(
        self,
        organization_id: UUID,
    ) -> Organization | None:
        """Obtiene y bloquea una organización dentro de la transacción actual."""
        ...

    async def update(self, organization: Organization) -> Organization:
        """Actualiza una organización."""
        ...
