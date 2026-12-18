from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from uuid import UUID

from knowflow.domain.value_objects.identifiers import generate_id


@dataclass(frozen=True, slots=True)
class EvaluationDatasetCase:
    organization_id: UUID
    query: str
    relevant_chunks: Mapping[UUID, int] = field(default_factory=dict)
    expected_citations: frozenset[UUID] = field(default_factory=frozenset)
    id: UUID = field(default_factory=generate_id)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        query = self.query.strip()

        if not query:
            raise ValueError("Evaluation query cannot be empty")

        relevant_chunks = dict(self.relevant_chunks)
        expected_citations = frozenset(self.expected_citations)

        for chunk_id, relevance_score in relevant_chunks.items():
            if not isinstance(chunk_id, UUID):
                raise ValueError("Relevant chunk IDs must be UUIDs")

            if (
                not isinstance(relevance_score, int)
                or isinstance(relevance_score, bool)
                or not 0 <= relevance_score <= 3
            ):
                raise ValueError("Relevance score must be between 0 and 3")

        if not all(isinstance(chunk_id, UUID) for chunk_id in expected_citations):
            raise ValueError("Expected citation IDs must be UUIDs")

        object.__setattr__(self, "query", query)
        object.__setattr__(
            self,
            "relevant_chunks",
            MappingProxyType(relevant_chunks),
        )
        object.__setattr__(self, "expected_citations", expected_citations)
