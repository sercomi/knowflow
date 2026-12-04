from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RAGQuery:
    organization_id: UUID
    requester_id: UUID
    query: str

    def __post_init__(self) -> None:
        if not self.query or not self.query.strip():
            raise ValueError("query must not be empty")
