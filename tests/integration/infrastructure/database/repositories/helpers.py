from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.application.dto.embedded_document_chunk import (
    EmbeddedDocumentChunk,
)
from knowflow.application.use_cases.documents.upload_document import (
    UploadDocument,
)
from knowflow.domain.entities.evaluation_dataset import EvaluationDataset
from knowflow.domain.entities.evaluation_dataset_case import (
    EvaluationDatasetCase,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.value_objects.document_chunk import DocumentChunk
from knowflow.domain.value_objects.embedding import Embedding
from knowflow.infrastructure.database.models import DocumentChunkModel
from knowflow.infrastructure.database.repositories.document_chunk_repository import (
    SqlAlchemyDocumentChunkRepository,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)


async def create_document_version(
    *,
    session_factory,
    tmp_path: Path,
    organization_name: str = "Test Organization",
) -> tuple[UUID, UUID]:
    organization = Organization(name=f"{organization_name}-{uuid4()}")
    user = User(
        email=f"user-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    membership = Membership(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.users.create(user)
        await uow.memberships.create(membership)
        await uow.commit()

    storage = LocalDocumentStorage(
        base_path=tmp_path / str(uuid4()),
    )

    validator = MagicMock()
    validator.validate.return_value = MagicMock(
        content_type="text/plain",
    )

    use_case = UploadDocument(
        uow=SqlAlchemyUnitOfWork(session_factory),
        storage=storage,
        validator=validator,
    )

    result = await use_case.execute(
        organization_id=organization.id,
        requester_id=user.id,
        filename="document.txt",
        content=b"Document content for integration testing.",
    )

    return organization.id, result.version.id


async def create_evaluation_dataset(
    *,
    session: AsyncSession,
    session_factory,
    tmp_path: Path,
) -> tuple[EvaluationDataset, tuple[UUID, ...]]:
    organization_id, version_id = await create_document_version(
        session_factory=session_factory,
        tmp_path=tmp_path,
    )

    chunks = (
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content="First evaluation chunk",
                chunk_index=0,
                start_char=0,
                end_char=22,
                page_numbers=(1,),
            ),
            embedding=Embedding(
                vector=tuple([0.1] * 1536),
                model="test-model",
            ),
        ),
        EmbeddedDocumentChunk(
            chunk=DocumentChunk(
                content="Second evaluation chunk",
                chunk_index=1,
                start_char=22,
                end_char=45,
                page_numbers=(2,),
            ),
            embedding=Embedding(
                vector=tuple([0.2] * 1536),
                model="test-model",
            ),
        ),
    )

    chunk_repository = SqlAlchemyDocumentChunkRepository(session)

    await chunk_repository.create_many(
        document_version_id=version_id,
        organization_id=organization_id,
        chunks=chunks,
    )
    await session.flush()

    result = await session.execute(
        select(DocumentChunkModel.id)
        .where(
            DocumentChunkModel.document_version_id == version_id,
            DocumentChunkModel.organization_id == organization_id,
        )
        .order_by(DocumentChunkModel.chunk_index)
    )
    chunk_ids = tuple(result.scalars().all())

    dataset = EvaluationDataset(
        organization_id=organization_id,
        name="Integration evaluation dataset",
        description="Dataset used in integration tests",
        versions=(),
    )

    case = EvaluationDatasetCase(
        organization_id=organization_id,
        query="How does the system work?",
        relevant_chunks={
            chunk_ids[0]: 3,
            chunk_ids[1]: 2,
        },
        expected_citations=frozenset({chunk_ids[0]}),
    )

    dataset = dataset.add_case(case)

    return dataset, chunk_ids
