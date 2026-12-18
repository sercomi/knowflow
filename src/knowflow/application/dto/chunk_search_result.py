from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ChunkSearchResult:
    chunk_id: UUID
    document_id: UUID
    document_version_id: UUID
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    page_numbers: tuple[int, ...]
    score: float
