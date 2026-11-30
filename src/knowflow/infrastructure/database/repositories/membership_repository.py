from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.models import MembershipModel


class SqlAlchemyMembershipRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, membership: Membership) -> Membership:
        model = MembershipModel(
            id=membership.id,
            user_id=membership.user_id,
            organization_id=membership.organization_id,
            role=membership.role,
            is_active=membership.is_active,
            created_at=membership.created_at,
        )

        self._session.add(model)
        await self._session.flush()

        return self._to_domain(model)

    async def get_by_id(
        self,
        membership_id: UUID,
        organization_id: UUID,
    ) -> Membership | None:
        result = await self._session.scalar(
            select(MembershipModel).where(
                MembershipModel.id == membership_id,
                MembershipModel.organization_id == organization_id,
            )
        )

        if result is None:
            return None

        return self._to_domain(result)

    async def get_by_user_and_organization(
        self,
        user_id: UUID,
        organization_id: UUID,
    ) -> Membership | None:
        result = await self._session.scalar(
            select(MembershipModel).where(
                MembershipModel.user_id == user_id,
                MembershipModel.organization_id == organization_id,
            )
        )

        if result is None:
            return None

        return self._to_domain(result)

    async def list_by_organization(
        self,
        organization_id: UUID,
    ) -> list[Membership]:
        result = await self._session.scalars(
            select(MembershipModel).where(
                MembershipModel.organization_id == organization_id
            )
        )

        return [self._to_domain(model) for model in result.all()]

    async def count_active_owners(self, organization_id: UUID) -> int:
        result = await self._session.scalar(
            select(func.count())
            .select_from(MembershipModel)
            .where(
                MembershipModel.organization_id == organization_id,
                MembershipModel.role == MembershipRole.OWNER,
                MembershipModel.is_active.is_(True),
            )
        )

        return result or 0

    async def update(
        self,
        membership: Membership,
        organization_id: UUID,
    ) -> Membership:
        result = await self._session.scalar(
            select(MembershipModel).where(
                MembershipModel.id == membership.id,
                MembershipModel.organization_id == organization_id,
            )
        )

        if result is None:
            raise EntityNotFoundError("Membership not found")

        result.role = membership.role
        result.is_active = membership.is_active

        await self._session.flush()

        return self._to_domain(result)

    @staticmethod
    def _to_domain(model: MembershipModel) -> Membership:
        return Membership(
            id=model.id,
            user_id=model.user_id,
            organization_id=model.organization_id,
            role=model.role,
            is_active=model.is_active,
            created_at=model.created_at,
        )
