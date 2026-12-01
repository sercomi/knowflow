from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.entities.document import Document
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.models import DocumentModel


class SqlAlchemyDocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, document: Document) -> None:
        model = DocumentModel(
            id=document.id,
            organization_id=document.organization_id,
            name=document.name,
            description=document.description,
            is_active=document.is_active,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )
        self._session.add(model)

    async def get_by_id(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> Document | None:
        statement = select(DocumentModel).where(
            DocumentModel.id == document_id,
            DocumentModel.organization_id == organization_id,
            DocumentModel.is_active.is_(True),
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        return self._to_domain(model) if model is not None else None

    async def list_by_organization(
        self,
        organization_id: UUID,
        offset: int,
        limit: int,
    ) -> list[Document]:
        statement = (
            select(DocumentModel)
            .where(
                DocumentModel.organization_id == organization_id,
                DocumentModel.is_active.is_(True),
            )
            .order_by(DocumentModel.created_at.desc(), DocumentModel.id.desc())
            .offset(offset)
            .limit(limit)
        )

        result = await self._session.execute(statement)
        models = result.scalars().all()

        return [self._to_domain(model) for model in models]

    async def update(
        self,
        document: Document,
        organization_id: UUID,
    ) -> None:
        statement = (
            update(DocumentModel)
            .where(
                DocumentModel.id == document.id,
                DocumentModel.organization_id == organization_id,
                DocumentModel.is_active.is_(True),
            )
            .values(
                name=document.name,
                description=document.description,
                is_active=document.is_active,
                updated_at=document.updated_at,
            )
            .returning(DocumentModel.id)
        )

        result = await self._session.execute(statement)

        if result.scalar_one_or_none() is None:
            raise EntityNotFoundError("Document not found")

    @staticmethod
    def _to_domain(model: DocumentModel) -> Document:
        return Document(
            id=model.id,
            organization_id=model.organization_id,
            name=model.name,
            description=model.description,
            is_active=model.is_active,
            created_at=model.created_at,
            updated_at=model.updated_at,
        )

    async def get_by_id_including_inactive(
        self,
        document_id: UUID,
        organization_id: UUID,
    ) -> Document | None:
        statement = select(DocumentModel).where(
            DocumentModel.id == document_id,
            DocumentModel.organization_id == organization_id,
        )

        result = await self._session.execute(statement)
        model = result.scalar_one_or_none()

        if model is None:
            return None

        return self._to_domain(model)
