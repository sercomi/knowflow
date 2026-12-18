from types import TracebackType
from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.ports.chunk_search_repository import (
    ChunkSearchRepository,
)
from knowflow.application.ports.document_chunk_repository import DocumentChunkRepository
from knowflow.application.ports.document_repository import DocumentRepository
from knowflow.application.ports.document_version_repository import (
    DocumentVersionRepository,
)
from knowflow.application.ports.evaluation_comparison_repository import (
    EvaluationComparisonRepository,
)
from knowflow.application.ports.evaluation_dataset_repository import (
    EvaluationDatasetRepository,
)
from knowflow.application.ports.evaluation_run_repository import (
    EvaluationRunRepository,
)
from knowflow.application.ports.membership_repository import MembershipRepository
from knowflow.application.ports.organization_repository import OrganizationRepository
from knowflow.application.ports.refresh_token_repository import RefreshTokenRepository
from knowflow.application.ports.user_repository import UserRepository
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyChunkSearchRepository,
    SqlAlchemyDocumentChunkRepository,
    SqlAlchemyDocumentRepository,
    SqlAlchemyDocumentVersionRepository,
    SqlAlchemyEvaluationComparisonRepository,
    SqlAlchemyEvaluationDatasetRepository,
    SqlAlchemyEvaluationRunRepository,
    SqlAlchemyMembershipRepository,
    SqlAlchemyOrganizationRepository,
    SqlAlchemyRefreshTokenRepository,
    SqlAlchemyUserRepository,
)


class SqlAlchemyUnitOfWork:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._session_factory = session_factory
        self._session: AsyncSession | None = None

        self.users: UserRepository
        self.organizations: OrganizationRepository
        self.memberships: MembershipRepository
        self.documents: DocumentRepository
        self.document_versions: DocumentVersionRepository
        self.refresh_tokens: RefreshTokenRepository
        self.chunk_search: ChunkSearchRepository
        self.document_chunks: DocumentChunkRepository
        self.evaluation_datasets: EvaluationDatasetRepository
        self.evaluation_runs: EvaluationRunRepository
        self.evaluation_comparisons: EvaluationComparisonRepository

    async def __aenter__(self) -> Self:
        session = self._session_factory()
        self._session = session

        self.users = SqlAlchemyUserRepository(session)
        self.organizations = SqlAlchemyOrganizationRepository(session)
        self.memberships = SqlAlchemyMembershipRepository(session)
        self.documents = SqlAlchemyDocumentRepository(session)
        self.document_versions = SqlAlchemyDocumentVersionRepository(session)
        self.refresh_tokens = SqlAlchemyRefreshTokenRepository(session)
        self.chunk_search = SqlAlchemyChunkSearchRepository(session)
        self.document_chunks = SqlAlchemyDocumentChunkRepository(session)
        self.evaluation_datasets = SqlAlchemyEvaluationDatasetRepository(session)
        self.evaluation_runs = SqlAlchemyEvaluationRunRepository(session)
        self.evaluation_comparisons = SqlAlchemyEvaluationComparisonRepository(session)

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._session is None:
            return

        try:
            if exc_type is not None or self._session.in_transaction():
                await self._session.rollback()
        finally:
            await self._session.close()
            self._session = None

    async def commit(self) -> None:
        if self._session is None:
            raise RuntimeError("UnitOfWork is not active")

        try:
            await self._session.commit()
        except BaseException:
            await self._session.rollback()
            raise

    async def rollback(self) -> None:
        if self._session is None:
            raise RuntimeError("UnitOfWork is not active")

        await self._session.rollback()
