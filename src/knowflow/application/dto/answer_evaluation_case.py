from dataclasses import dataclass
from uuid import UUID

from knowflow.application.dto.rag_response import RAGResponse


@dataclass(frozen=True, slots=True)
class AnswerEvaluationCase:
    organization_id: UUID
    query: str
    rag_response: RAGResponse
    contexts: tuple[str, ...]
    expected_citation_ids: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.contexts, tuple):
            raise TypeError("contexts must be a tuple")

        if not isinstance(self.organization_id, UUID):
            raise TypeError("organization_id must be a UUID")

        if not self.query or not self.query.strip():
            raise ValueError("query must not be empty")

        if not isinstance(self.rag_response, RAGResponse):
            raise TypeError("rag_response must be a RAGResponse instance")

        if any(not context or not context.strip() for context in self.contexts):
            raise ValueError("contexts must not contain empty values")

        if self.expected_citation_ids is not None:
            if not isinstance(self.expected_citation_ids, frozenset):
                raise TypeError("expected_citation_ids must be a frozenset")

            if any(
                not citation_id or not citation_id.strip()
                for citation_id in self.expected_citation_ids
            ):
                raise ValueError("expected_citation_ids must not contain empty values")
