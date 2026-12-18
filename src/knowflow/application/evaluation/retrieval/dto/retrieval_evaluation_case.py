from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    query_id: str
    relevance_by_chunk_id: Mapping[str, int]

    def __post_init__(self) -> None:
        if not self.query_id.strip():
            raise ValueError("query_id cannot be empty")

        relevance = dict(self.relevance_by_chunk_id)

        if not relevance:
            raise ValueError("relevance_by_chunk_id cannot be empty")

        for chunk_id, score in relevance.items():
            if not chunk_id.strip():
                raise ValueError("chunk IDs cannot be empty")

            if isinstance(score, bool) or not isinstance(score, int):
                raise ValueError("Relevance scores must be integers")

            if not 0 <= score <= 3:
                raise ValueError("Relevance scores must be between 0 and 3")

        if not any(score > 0 for score in relevance.values()):
            raise ValueError("At least one chunk must be relevant")

        object.__setattr__(
            self,
            "relevance_by_chunk_id",
            MappingProxyType(relevance),
        )
