from types import TracebackType
from typing import Protocol, Self

from knowflow.application.ports.chunk_search_repository import (
    ChunkSearchRepository,
)
from knowflow.application.ports.document_chunk_repository import (
    DocumentChunkRepository,
)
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
from knowflow.application.ports.refresh_token_repository import (
    RefreshTokenRepository,
)
from knowflow.application.ports.user_repository import UserRepository


class UnitOfWork(Protocol):
    users: UserRepository
    organizations: OrganizationRepository
    memberships: MembershipRepository
    documents: DocumentRepository
    document_versions: DocumentVersionRepository
    refresh_tokens: RefreshTokenRepository
    chunk_search: ChunkSearchRepository
    document_chunks: DocumentChunkRepository
    evaluation_datasets: EvaluationDatasetRepository
    evaluation_runs: EvaluationRunRepository
    evaluation_comparisons: EvaluationComparisonRepository

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...
