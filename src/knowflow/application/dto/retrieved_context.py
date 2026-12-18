from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    evidence_id: str
    document_id: UUID
    document_version_id: UUID
    chunk_id: UUID
    chunk_index: int
    content: str
    page_numbers: tuple[int, ...]
    start_char: int
    end_char: int
    score: float

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("evidence_id must not be empty")

        if self.chunk_index < 0:
            raise ValueError("chunk_index must be greater than or equal to 0")

        if not self.content or not self.content.strip():
            raise ValueError("content must not be empty")

        if self.start_char < 0:
            raise ValueError("start_char must be greater than or equal to 0")

        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")

        if any(page < 1 for page in self.page_numbers):
            raise ValueError("page_numbers must contain positive integers")
