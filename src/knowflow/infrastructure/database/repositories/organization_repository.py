from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.organization import Organization
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.models import OrganizationModel


class SqlAlchemyOrganizationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, organization: Organization) -> Organization:
        model = OrganizationModel(
            id=organization.id,
            name=organization.name,
            is_active=organization.is_active,
            created_at=organization.created_at,
        )

        self._session.add(model)
        await self._session.flush()

        return self._to_domain(model)

    async def get_by_id(
        self,
        organization_id: UUID,
    ) -> Organization | None:
        result = await self._session.scalar(
            select(OrganizationModel).where(OrganizationModel.id == organization_id)
        )

        if result is None:
            return None

        return self._to_domain(result)

    async def get_by_id_for_update(
        self,
        organization_id: UUID,
    ) -> Organization | None:
        result = await self._session.scalar(
            select(OrganizationModel)
            .where(OrganizationModel.id == organization_id)
            .with_for_update()
        )

        if result is None:
            return None

        return self._to_domain(result)

    async def update(self, organization: Organization) -> Organization:
        model = await self._session.get(
            OrganizationModel,
            organization.id,
        )

        if model is None:
            raise EntityNotFoundError("Organization not found")

        model.name = organization.name
        model.is_active = organization.is_active

        await self._session.flush()

        return self._to_domain(model)

    @staticmethod
    def _to_domain(model: OrganizationModel) -> Organization:
        return Organization(
            id=model.id,
            name=model.name,
            is_active=model.is_active,
            created_at=model.created_at,
        )
